"""
推理脚本：加载已经训练好的 Shakespeare 模型，和它进行"续写式交互"。

用法：
    # 用默认保存的权重，走 CausalSelfAttention
    python3 inference.py

    # 用 FlashAttention
    python3 inference.py --use_flash

    # 加载自己指定的权重文件
    python3 inference.py --checkpoint results/shakespear_model.pt

    # 改温度 / 采样个数 / 每次生成的字符数
    python3 inference.py --temperature 0.7 --top_k 40 --max_new_tokens 300

交互说明：
    这是预训练模型 (Pretrained model)，不是对话模型 (Chat model)。
    它做的事情是："根据你给的开头，往下续写莎士比亚风格的文本"。
    所以你给它一个好的开头很重要，比如：
        > ROMEO:
        > To be, or not to be:
        > PELCANIO: O, my heart!
"""

import argparse
import math
import sys
from pathlib import Path

import torch
from torch import nn

# 把训练脚本里的所有组件直接加载（因为它们定义在同一个文件里）
TRAIN_SCRIPT = Path(__file__).parent / "train_shakespear.py"
if not TRAIN_SCRIPT.exists():
    raise FileNotFoundError(f"找不到训练脚本：{TRAIN_SCRIPT}，请确认 inference.py 和 train_shakespear.py 在同一目录")

# 用 exec 加载 CausalSelfAttention / FlashAttention / CharTokenizer / ShakespearModel 等
import importlib.util
spec = importlib.util.spec_from_file_location("train_shakespear", TRAIN_SCRIPT)
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

ShakespearModel = train_mod.ShakespearModel
CharTokenizer = train_mod.CharTokenizer


def load_checkpoint(checkpoint_path, device):
    """从 pt 文件恢复：模型权重 + tokenizer + 配置"""
    data = torch.load(checkpoint_path, map_location=device)
    model_state = data["model_state_dict"]
    config = data["config"]
    stoi = data["tokenizer_stoi"]
    itos = data["tokenizer_itos"]

    # 构造一个 tokenizer（不用从文本重新统计，直接用保存下来的映射）
    tokenizer = object.__new__(CharTokenizer)
    tokenizer.stoi = stoi
    tokenizer.itos = itos
    tokenizer.vocab_size = len(stoi)
    tokenizer.chars = sorted(stoi.keys())

    return model_state, config, tokenizer


@torch.no_grad()
def generate_stream(
    model,
    tokenizer,
    prompt_ids,
    max_new_tokens,
    block_size,
    temperature,
    top_k,
):
    """流式生成：一个字符一个字符地 yield 出来，看起来像在"打字"。"""
    model.eval()
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=next(model.parameters()).device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)[:, -1, :] / temperature

        if top_k > 0:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")

        probs = torch.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, idx_next], dim=1)

        next_char = tokenizer.decode([idx_next.item()])
        yield next_char


def main():
    parser = argparse.ArgumentParser(description="和 Shakespeare 预训练模型做续写交互")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(TRAIN_SCRIPT.parent / "results" / "shakespear_model.pt"),
        help="权重文件路径（默认：results/shakespear_model.pt）",
    )
    parser.add_argument("--use_flash", action="store_true", help="用 FlashAttention 推理，更快")
    parser.add_argument("--temperature", type=float, default=0.7, help="采样温度（越小越保守，越大越有创造性）")
    parser.add_argument("--top_k", type=int, default=40, help="每次从概率最高的前 K 个里采样")
    parser.add_argument("--max_new_tokens", type=int, default=400, help="每次最多生成多少个字符")
    parser.add_argument("--cpu", action="store_true", help="强制用 CPU（默认自动选 CUDA 如果有）")
    args = parser.parse_args()

    # --- 设备 ---
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备：{device}")
    print(f"Attention：{'FlashAttention (SDPA)' if args.use_flash else 'CausalSelfAttention (标准)'}")
    print(f"温度={args.temperature}, top_k={args.top_k}, 每次最多生成={args.max_new_tokens} 字符")

    # --- 加载数据 + tokenizer ---
    # CharTokenizer 需要从完整文本构造（训练脚本里的做法）。
    # 我们复用训练脚本里的 get_experiment_data，然后构建 tokenizer。
    # 注意：训练脚本里 sys.path 是针对它自己的目录写的，所以这里要确保能 import。
    project_root = TRAIN_SCRIPT.resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    from modules.common.data_sources import get_experiment_data
    text = get_experiment_data("shakespeare")
    tokenizer = CharTokenizer(text)

    # --- 建模型 + 加载权重 ---
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"\n⚠️  找不到权重文件：{ckpt_path}")
        print("  请先运行 `python3 train_shakespear.py` 训练一个模型，")
        print("  或者用 `--checkpoint 路径` 指定正确的 pt 文件。")
        sys.exit(1)

    state_dict, saved_config, saved_tokenizer_data = None, None, None
    try:
        raw = torch.load(ckpt_path, map_location=device)
        state_dict = raw["model_state_dict"]
        saved_config = raw["config"]
        # 如果 checkpoint 里存了 tokenizer 映射，用它（保险）
        if "tokenizer_stoi" in raw:
            tokenizer.stoi = raw["tokenizer_stoi"]
            tokenizer.itos = raw["tokenizer_itos"]
            tokenizer.vocab_size = len(tokenizer.stoi)
    except Exception as e:
        print(f"⚠️  权重文件读取失败：{e}")
        sys.exit(1)

    dim = saved_config["dim"]
    heads = saved_config["heads"]
    depth = saved_config["depth"]
    block_size = saved_config["block_size"]
    ffn_mult = saved_config.get("ffn_mult", 4)  # 老的 checkpoint 没有 ffn_mult，默认 4
    vocab_size = saved_config.get("vocab_size", tokenizer.vocab_size)

    print(f"\n模型配置：dim={dim}, heads={heads}, depth={depth}, block_size={block_size}, ffn_mult={ffn_mult}, vocab={vocab_size}")

    model = ShakespearModel(
        vocab_size, dim, heads,
        depth=depth, max_seq_len=block_size,
        use_flash=args.use_flash, ffn_mult=ffn_mult,
    ).to(device)
    model.load_state_dict(state_dict, strict=False)  # strict=False 允许 buffer 略不一致
    print(f"✅ 模型加载完成：{ckpt_path.name}")
    print(f"模型参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # --- 交互主循环 ---
    print("\n" + "=" * 60)
    print("📜  Shakespeare 续写交互")
    print("   提示：这是预训练模型，请给它一个开头让它续写")
    print("   示例输入：`ROMEO:`  或  `To be, or not`  或  `KING:`")
    print("   输入 `exit` 或 Ctrl+C 退出")
    print("=" * 60)

    try:
        while True:
            try:
                prompt = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                break

            if not prompt:
                continue
            if prompt.lower() in ("exit", "quit", "q"):
                print("再见！")
                break

            # 把用户输入转成 id 序列
            try:
                prompt_ids = [tokenizer.stoi[c] for c in prompt]
            except KeyError as e:
                print(f"⚠️  输入里的字符 '{e.args[0]}' 不在词表里（训练数据里没有），跳过。")
                continue

            print(f"\n[模型续写中...]\n")
            # 先把用户给的开头打出来（视觉上连贯）
            print(prompt, end="", flush=True)

            # 流式生成，一个字符一个字符地打印
            generated = []
            try:
                for ch in generate_stream(
                    model,
                    tokenizer,
                    prompt_ids,
                    max_new_tokens=args.max_new_tokens,
                    block_size=block_size,
                    temperature=args.temperature,
                    top_k=args.top_k,
                ):
                    print(ch, end="", flush=True)
                    generated.append(ch)
            except KeyboardInterrupt:
                print("\n[用户中断当前生成]")

            print()  # 换行，下次循环更清爽

    except KeyboardInterrupt:
        print("\n\n再见！")


if __name__ == "__main__":
    main()