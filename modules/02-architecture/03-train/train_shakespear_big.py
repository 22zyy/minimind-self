import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn

# 添加项目根目录到 sys.path，确保能找到 modules 包
import sys
project_root = Path(__file__).resolve().parents[3]
sys.path.append(str(project_root))

SEED = 42
RESULTS_DIR = Path(__file__).parent / "results" # 结果目录

# RMSNorm 层，用于归一化，参数分别是维度和一个小的 epsilon 值，防止除零
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True) + self.eps))
    
# 预计算 ROPE 位置编码，参数分别是维度、最大序列长度和基数
def precompute_rope(dim, max_seq_len, rope_base = 10000.0):
    freqs = 1.0/(rope_base ** (torch.arange(0,dim,2).float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float)
    freqs = torch.outer(t, freqs) #torch.outer 计算外积
    # 标准 RoPE：每个频率重复 2 次（相邻两维共享同一频率）
    # [cos0, cos0, cos1, cos1, ..., cos_{d/2-1}, cos_{d/2-1}]
    cos = torch.repeat_interleave(freqs.cos(), 2, dim=-1)
    sin = torch.repeat_interleave(freqs.sin(), 2, dim=-1)
    return cos, sin

# 应用 ROPE 位置编码，参数分别是查询、键值、cos 和 sin 两个张量
def apply_rope(q,k,cos,sin):
    # 标准 RoPE：相邻两维组成二维向量旋转
    # (x0, x1) -> (-x1, x0)，即偶数维取负后的奇数维，奇数维取偶数维
    def rotate_half(x):
        rotated = torch.zeros_like(x)
        rotated[..., 0::2] = -x[..., 1::2]
        rotated[..., 1::2] = x[..., 0::2]
        return rotated
    q_embed = q*cos + rotate_half(q) * sin
    k_embed = k*cos + rotate_half(k) * sin
    return q_embed, k_embed

class CausalSelfAttention(nn.Module):
    """普通的 Causal Self-Attention：手动实现 softmax(q@k)@v，便于学习和调试"""
    def __init__(self, dim, heads, max_seq_len, dropout=0.15):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.heads_dim = dim//heads
        self.qkv = nn.Linear(dim, dim*3, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool())
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, self.heads_dim).transpose(1,2)
        k = k.view(B, T, self.heads, self.heads_dim).transpose(1,2)
        v = v.view(B, T, self.heads, self.heads_dim).transpose(1,2)
        q, k = apply_rope(q, k, cos, sin)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.heads_dim)
        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        mixed = weights @ v
        out = mixed.transpose(1,2).contiguous().view(B, T, C)
        return self.resid_dropout(self.o_proj(out))


class FlashAttention(nn.Module):
    """FlashAttention：用 PyTorch 2.0 的 scaled_dot_product_attention，更快更省显存
    数学上和 CausalSelfAttention 等价，但算子融合后：
    - 避免了构造完整的 (T, T) attention 矩阵
    - 使用 FlashAttention / Memory-Efficient Attention 内核
    """
    def __init__(self, dim, heads, max_seq_len, dropout=0.1):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.heads_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.attn_dropout_p = dropout  # SDPA 直接传 dropout 概率
        self.resid_dropout = nn.Dropout(dropout)
        # max_seq_len 暂时保留，便于和另一个 Attention 保持同样的接口
        _ = max_seq_len

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, self.heads_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.heads_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.heads_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        # 核心一行：PyTorch 2.0 的 SDPA 会自动选 Flash / Memory-Efficient / Math 内核
        # is_causal=True 等价于原来的上三角掩码
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.o_proj(out))
    
# SwiGLUFFN 层，用于自注意力机制
class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):  # ✅ 加 dropout 参数
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)    # ✅ 定义 dropout 层

    def forward(self, x):
        return self.dropout(self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)))    


class DecoderBlock(nn.Module):
    def __init__(self, dim, heads, max_seq_len, hidden_dim, dropout=0.1, use_flash=False):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        attn_cls = FlashAttention if use_flash else CausalSelfAttention
        self.attn = attn_cls(dim, heads, max_seq_len, dropout)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, hidden_dim, dropout)

    def forward(self, x, cos, sin):
        x = self.attn(self.attn_norm(x), cos, sin) + x
        return self.ffn(self.ffn_norm(x)) + x

class ShakespearModel(nn.Module):
    def __init__(self, vocab_size, dim, heads, depth=4, max_seq_len=512, dropout=0.1, use_flash=False, ffn_mult=4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        head_dim = dim // heads
        hidden_dim = dim * ffn_mult  # FFN 中间层大小 = dim * ffn_mult

        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            DecoderBlock(dim, heads, max_seq_len, hidden_dim, dropout, use_flash=use_flash)
            for _ in range(depth)
        ])
        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        freqs_cos, freqs_sin = precompute_rope(head_dim, max_seq_len)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.embed(idx)
        cos = self.freqs_cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.freqs_sin[:T].unsqueeze(0).unsqueeze(0)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.final_norm(x)
        return self.lm_head(x)
    
# 字符级分词器，用于将文本转换为索引列表，以及将索引列表转换回文本
class CharTokenizer:
    def __init__(self, texts):
        self.chars = sorted(set(texts)) # 去重并排序
        self.vocab_size = len(self.chars) # 词汇表大小
        self.stoi = {c: i for i, c in enumerate(self.chars)} # 字符到索引的映射
        self.itos = {i: c for i, c in enumerate(self.chars)} # 索引到字符的映射
    
    def encode(self, text):
        return [self.stoi[c] for c in text] # 将文本编码为索引列表
    
    def decode(self, indices):
        return ''.join([self.itos[i] for i in indices]) # 将索引列表解码为文本


# BPE (Byte-Pair Encoding) 分词器
# 工作原理：
#   1. 初始：每个字符就是一个 token（和 CharTokenizer 一样）
#   2. 训练：统计文本中相邻 token 对的出现频率，把最频繁的一对合并成一个新 token
#   3. 重复步骤 2，直到达到目标词表大小
# 这样 "the" 可能变成一个 token，而不是 t/h/e 三个 token
class BPETokenizer:
    def __init__(self, text, target_vocab_size=500):
        """
        训练一个 BPE 分词器。
        text: 用于训练的原始文本
        target_vocab_size: 最终词表大小（包括初始字符）。
                           对 TinyShakespeare 这样 ~1MB 的数据，
                           500-1000 是合理范围。
        """
        import time as _time
        import collections as _collections

        # 初始词表就是所有出现过的字符
        initial_vocab = sorted(set(text))
        self.itos = {i: c for i, c in enumerate(initial_vocab)}
        char_to_id = {c: i for i, c in enumerate(initial_vocab)}

        # 把文本字符序列转成 token id 序列
        # 用 list 存储，支持 O(1) 的元素访问和修改
        ids = [char_to_id[c] for c in text]
        N = len(ids)

        # 用双向链表指针来高效维护"相邻"关系：
        #   prev[i] = 前一个 token 的索引，next[i] = 后一个 token 的索引
        # 合并 i 和 next[i] 时：
        #   - 把 ids[i] 改成新 id
        #   - 把 i 后面的 token 从链表中"摘除"（更新 prev/next 绕过它）
        # 这样每次合并不用重建整个列表，O(1) 完成
        prev = list(range(-1, N - 1))  # prev[i] = i-1（prev[0] = -1 表示没有前驱）
        nxt = list(range(1, N + 1))     # nxt[i] = i+1（nxt[N-1] = N 表示没有后继）
        alive = [True] * N              # 哪些位置还有效（未被合并掉）

        self.merges = []
        next_id = len(initial_vocab)

        num_merges = max(0, target_vocab_size - len(initial_vocab))
        print(f"训练 BPE：初始 {len(initial_vocab)} 个字符 token，还需 {num_merges} 次合并…")
        t0 = _time.time()

        # 核心技巧：维护一个 pair_count dict，key=(left_id, right_id)，value=出现次数
        # 每次合并只需要局部更新受影响的几个 pair，不用重算整个文本
        pair_count = _collections.Counter()
        pair_positions = _collections.defaultdict(set)  # 存每个 pair 在哪些位置出现（索引指向左边的 token）
        for i in range(N - 1):
            pair = (ids[i], ids[i + 1])
            pair_count[pair] += 1
            pair_positions[pair].add(i)

        for merge_i in range(num_merges):
            if not pair_count:
                break

            # 找到最频繁的一对
            best_pair, best_count = pair_count.most_common(1)[0]
            if best_count < 2:
                break

            # 把 best_pair 合并成新 token id = next_id
            self.merges.append((best_pair, next_id))
            self.itos[next_id] = self.itos[best_pair[0]] + self.itos[best_pair[1]]

            # 遍历所有 best_pair 出现的位置，逐个合并
            # 注意：要先把位置收集到 list，遍历过程中 pair_positions 会变
            positions_to_merge = sorted(pair_positions[best_pair])
            del pair_positions[best_pair]
            del pair_count[best_pair]

            for i in positions_to_merge:
                if not alive[i] or nxt[i] >= N:
                    continue  # 这个位置已经被之前的合并改变了，跳过
                j = nxt[i]  # 右边相邻的位置
                if not alive[j] or ids[i] != best_pair[0] or ids[j] != best_pair[1]:
                    continue

                # --- 合并前：先从 pair_count 里移除 i 和 j 参与的相邻对 ---
                # 左边的对 (ids[prev[i]], ids[i])
                if prev[i] >= 0 and alive[prev[i]]:
                    left_pair = (ids[prev[i]], ids[i])
                    if left_pair in pair_count:
                        pair_count[left_pair] -= 1
                        if pair_count[left_pair] <= 0:
                            del pair_count[left_pair]
                        pair_positions[left_pair].discard(prev[i])
                # 右边的对 (ids[j], ids[nxt[j]])
                if nxt[j] < N and alive[nxt[j]]:
                    right_pair = (ids[j], ids[nxt[j]])
                    if right_pair in pair_count:
                        pair_count[right_pair] -= 1
                        if pair_count[right_pair] <= 0:
                            del pair_count[right_pair]
                        pair_positions[right_pair].discard(j)

                # --- 执行合并：位置 i 的值变成新 id，位置 j 死掉 ---
                ids[i] = next_id
                alive[j] = False
                # 把 i 的 next 指向 j 的 next，j 的 next 的 prev 指向 i
                old_next_of_j = nxt[j]
                nxt[i] = old_next_of_j
                if old_next_of_j < N:
                    prev[old_next_of_j] = i

                # --- 合并后：加入两个新的相邻对 ---
                # 新的左边对 (ids[prev[i]], ids[i]=new_id)
                if prev[i] >= 0 and alive[prev[i]]:
                    new_left_pair = (ids[prev[i]], ids[i])
                    pair_count[new_left_pair] += 1
                    pair_positions[new_left_pair].add(prev[i])
                # 新的右边对 (ids[i]=new_id, ids[nxt[i]])
                if nxt[i] < N and alive[nxt[i]]:
                    new_right_pair = (ids[i], ids[nxt[i]])
                    pair_count[new_right_pair] += 1
                    pair_positions[new_right_pair].add(i)

            next_id += 1

            if (merge_i + 1) % 50 == 0 or merge_i == num_merges - 1:
                elapsed = _time.time() - t0
                print(f"  已合并 {merge_i + 1}/{num_merges} 次，当前词表大小 {next_id}，用时 {elapsed:.1f}s")

        self.vocab_size = next_id
        self.stoi = {v: k for k, v in self.itos.items()}
        self.merge_lookup = {pair: new_id for pair, new_id in self.merges}

    def encode(self, text):
        """将字符串编码为 token id 列表。"""
        if not text:
            return []
        # 先把每个字符转成初始 id
        ids = []
        for c in text:
            if c in self.stoi:
                ids.append(self.stoi[c])
            else:
                ids.append(0)

        # 反复应用合并规则，直到没有更多可合并的
        changed = True
        while changed:
            changed = False
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) in self.merge_lookup:
                    new_ids.append(self.merge_lookup[(ids[i], ids[i + 1])])
                    i += 2
                    changed = True
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

        return ids

    def decode(self, indices):
        """将 token id 列表解码为字符串。"""
        return ''.join(self.itos[i] for i in indices)


def get_batch(data, block_size, batch_size, device):
    # 从数据中随机采样一个批次
    idx = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in idx]) # 输入序列
    y = torch.stack([data[i+1:i+1+block_size] for i in idx]) # 目标序列，右移一位
    return x.to(device), y.to(device) # 将数据移动到指定设备

@torch.no_grad() # 禁用梯度计算，用于评估模型
# 评估模型在验证集上的损失，参数分别是模型、训练数据、验证数据、块大小、批次大小、设备和评估迭代次数
def estimate_loss(model, train_data, val_data, block_size, batch_size, device, eval_iter=50):
    model.eval() # 切换到评估模式
    losses = {}
    for split_name, split_data in[("train", train_data), ("val", val_data)]:
        total = 0.0        
        for _ in range(eval_iter):
            x, y = get_batch(split_data, block_size, batch_size, device)
            logits = model(x) # 前向传播
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) # 计算交叉熵损失
            total += loss.item()
        losses[split_name] = total / eval_iter # 平均损失
    model.train() # 切换回训练模式
    return losses

# 生成文本，参数分别是模型、分词器、输入索引、最大新令牌数、块大小、温度、top-k 采样参数
def generate(model, tokenizer, idx, max_new_tokens, block_size, temperature=0.8, top_k=40):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:] # 取最后 block_size 个令牌作为条件
        logits = model(idx_cond)[:, -1, :] / temperature # 取最后一个时间步的 logits, 并应用温度
        if(top_k > 0):
            v, _ = torch.topk(logits, top_k) # 取 top-k 的 logits
            logits[logits < v[:, [-1]]] = -float('Inf') # 将非 top-k 的 logits 设置为负无穷大
        probs = torch.softmax(logits, dim=-1) # 计算概率分布
        idx_next = torch.multinomial(probs, num_samples=1) # 从概率分布中采样下一个令牌
        idx = torch.cat([idx, idx_next], dim=1) # 连接当前索引和采样到的令牌
    return idx

def run(quick: bool, use_flash: bool, big: bool, cpu: bool = False, tokenizer_type: str = "char", vocab_size: int = None, data_path: str = None):
    torch.manual_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if cpu:
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备：{device}" + (" （强制使用 CPU）" if cpu else ""))
    print(f"分词器：{tokenizer_type}")
    print(f"Attention：{'FlashAttention (SDPA)' if use_flash else 'CausalSelfAttention (标准)'}")

    if use_flash and not hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        raise RuntimeError("当前 PyTorch 版本不支持 scaled_dot_product_attention，请升级到 PyTorch >= 2.0")

    # ===== 仅修改部分：默认使用完整 Shakespeare 数据集（需先用 data_process_shakespear.py 清洗）=====
    DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "shakespear_cleaned.txt"
    if data_path is None:
        # 默认用本地的完整版 Shakespeare（约 5.4MB）
        data_path = str(DEFAULT_DATA)
        if not Path(data_path).exists():
            # 如果还没有清洗过的文件，回退到原始 shakespear.txt
            raw_path = Path(__file__).resolve().parent / "data" / "shakespear.txt"
            if raw_path.exists():
                data_path = str(raw_path)
                print(f"⚠️  未找到 {DEFAULT_DATA.name}，请先运行 data_process_shakespear.py 清洗数据。")
                print(f"    当前使用原始 {raw_path.name} 进行训练。")
            else:
                raise FileNotFoundError(
                    f"找不到数据文件：{DEFAULT_DATA} 或 {raw_path}\n"
                    f"请把数据放在 data/ 目录，或使用 --data 指定路径"
                )

    p = Path(data_path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    text = p.read_text(encoding='utf-8')
    model_name = p.stem  # "shakespear_cleaned" 之类
    default_prompt = "KING:"  # 完整 Shakespeare 里有大量戏剧，用 KING: 作为续写起点
    print(f"数据文件：{p}")
    # ===== 仅修改部分结束 =====

    if tokenizer_type == "bpe":
        # 优先用用户传的 vocab_size，没有就用根据模式给的合理默认值
        if vocab_size is not None:
            target_vocab = vocab_size
        elif quick:
            target_vocab = 300
        elif big:
            target_vocab = 8000
        else:
            target_vocab = 5000
        tokenizer = BPETokenizer(text, target_vocab_size=target_vocab)
    else:
        tokenizer = CharTokenizer(text)
    print(f"词汇表大小: {tokenizer.vocab_size}")

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long) # 将文本编码为索引张量
    n = int(0.9 * len(data)) # 90% 用于训练
    train_data = data[:n]
    val_data = data[n:] # 10% 用于验证
    print(f"训练集大小: {len(train_data)}, 验证集大小: {len(val_data)}")

    # 三档配置：quick（测试）/ standard（默认）/ big（更强，收敛更好）
    # —— big 模式默认针对 4GB+ GPU 较激进，会根据可用显存自动下调 batch_size
    if quick:
        dim, depth, heads, block_size, batch_size, learning_rate, max_steps = \
            64, 2, 4, 64, 32, 1e-4, 2000
        ffn_mult = 4
    elif big:
        # big 模式默认先按 8GB+ GPU 给的配置，后面根据实际显存再调整
        dim, depth, heads, block_size, learning_rate, max_steps = \
            512, 4, 8, 512, 3e-4, 6000 #维度一开始是256
        # 默认 batch_size = 64  # 下面按 GPU 显存自动再下调
        ffn_mult = 8
        batch_size = 64
    else:
        dim, depth, heads, block_size, batch_size, learning_rate, max_steps = \
            256, 4, 4, 256, 64, 2e-4, 6000
        ffn_mult = 6
    print(f"模式：{'quick' if quick else ('big' if big else 'standard')}")

    # --- GPU 显存自动适配（big 模式）---
    # 4GB GPU 跑 big + ffn_mult=8 + block_size=512 很容易 OOM
    # 所以检测到小显存时自动把 batch_size 往下调。CPU 模式也会自动调更保守的配置。
    if big and cpu:
        ffn_mult = 6
        batch_size = 16
        max_steps = 6000
        block_size = 256
        print("ℹ️  检测到 CPU 模式，big 模式自动降到 dim=256, depth=4, heads=8, block_size=256, ffn_mult=6, batch_size=16 以避免太慢")
    elif big and torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_gb <= 5.0:       # ~4GB GPU
            batch_size = 16
            print(f"⚠️  检测到 GPU 只有 {total_gb:.1f}GB，为避免 OOM，big 模式 batch_size 自动设为 {batch_size}")
        elif total_gb <= 8.5:     # ~6-8GB GPU
            batch_size = 32
            print(f"ℹ️  检测到 GPU {total_gb:.1f}GB，big 模式 batch_size 自动设为 {batch_size}")
    # 手动覆盖：如果用户传了 --batch_size 会在 main 里处理（见下方）

    # --- 构建模型 ---
    model = ShakespearModel(
        tokenizer.vocab_size, dim, heads, depth=depth,
        max_seq_len=block_size, use_flash=use_flash,
        ffn_mult=ffn_mult,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_params / 1e6:.2f}M")
    print(f"配置: dim={dim}, depth={depth}, heads={heads}, block_size={block_size}, ffn_mult={ffn_mult}")

    # AdamW + 更细的正则：big 模式 weight_decay 更大
    wd = 0.1 if big else (0.03 if not quick else 0.01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
    warmup_steps = min(200, max_steps // 20)  # warmup 步数：前几步线性升到目标 lr
    max_grad_norm = 1.0  # gradient clipping，防止梯度爆炸

    start_time = time.time()
    best_val_loss = float('inf')
    patience = 0           # 从这里初始化，只初始化一次
    max_patience = 15       # 连续15次没变好就停止

    for step in range(max_steps):
        x, y = get_batch(train_data, block_size, batch_size, device)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        # warmup：前几步线性把 lr 升到目标值，再用 cosine 衰减
        if step < warmup_steps:
            for pg in optimizer.param_groups:
                pg["lr"] = learning_rate * (step + 1) / max(warmup_steps, 1)
        else:
            scheduler.step()

        if step % 100 == 0 or step == max_steps - 1:
            losses = estimate_loss(model, train_data, val_data, block_size, batch_size, device) # 评估损失
            elapsed = time.time() - start_time # 计算耗时
            lr = optimizer.param_groups[0]['lr'] # 获取当前学习率
            print(f"Step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, lr {lr:.6f}, time {elapsed:.2f}s")
            # 在 step 打印处添加：
            print(f"  perplexity: {math.exp(losses['val']):.4f}")

            # 在 step 循环末尾的保存逻辑中加判断
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                torch.save(model.state_dict(), RESULTS_DIR / "best_model.pt")
                print(f"  保存最佳模型，val loss: {best_val_loss:.4f}")
                patience = 0
            else:
                patience += 1
                if patience >= max_patience:
                    print(f"\n⚠️  早停！val loss 连续 {max_patience} 次没改善，停止训练")
                    break
    
    print(f"训练完成! 最佳模型 val loss: {best_val_loss:.4f}")
    print(f"训练耗时: {time.time() - start_time:.2f}s")
    print(f"模型保存在: {RESULTS_DIR / 'best_model.pt'}")
    print(f"生成示例文本:")
    model.eval()
    # 给模型一个短的开头，让它从这里续写（而不是从 256 个 token 0 / 空行开头）
    prompt_text = default_prompt
    prompt_ids = torch.tensor(
        [tokenizer.encode(prompt_text)], dtype=torch.long, device=device
    )
    output_idx = generate(model, tokenizer, prompt_ids, max_new_tokens=300, block_size=block_size)
    print(tokenizer.decode(output_idx[0].tolist())) # 解码并打印生成的文本

    RESULTS_DIR.mkdir(exist_ok=True) # 确保结果目录存在
    save_path = RESULTS_DIR / f"{model_name}_model.pt"
    checkpoint_data = {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": tokenizer.vocab_size,
            "dim": dim,
            "heads": heads,
            "depth": depth,
            "block_size": block_size,
            "ffn_mult": ffn_mult,
        },
        "tokenizer_type": tokenizer_type,
        "tokenizer_itos": tokenizer.itos,
        "best_val_loss": best_val_loss,
    }
    # BPE 分词器需要保存合并规则，才能在推理时重建同样的分词器
    if isinstance(tokenizer, BPETokenizer):
        checkpoint_data["tokenizer_merges"] = tokenizer.merges
    torch.save(checkpoint_data, save_path)
    print(f"模型保存在: {save_path}")

def main():
    parser = argparse.ArgumentParser(description="Transformer 训练（使用完整 Shakespeare 数据集）")
    parser.add_argument("--quick", action="store_true", help="快速模式（小模型、少步数）——用来确认代码能跑")
    parser.add_argument("--use_flash", action="store_true", help="使用 FlashAttention，更快更省显存（推荐配合 --big）")
    parser.add_argument("--big", action="store_true", help="加强模式：更大模型、更长上下文、训练更久（配合 CUDA + FlashAttention 效果最佳）")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU（不依赖 CUDA），但是会慢，一般最好别用")
    parser.add_argument("--tokenizer", default="char", choices=["char", "bpe"],
                        help="分词器：char=字符级（默认），bpe=BPE 子词级")
    parser.add_argument("--vocab-size", type=int, default=None,
                        help="BPE 词表大小（仅 --tokenizer bpe 时生效）。默认：quick=300，standard=2000-5000，big=3000-8000")
    parser.add_argument("--data", type=str, default=None,
                        help="自定义训练数据文件路径（UTF-8 文本）。不指定则使用 data/shakespear_cleaned.txt")
    args = parser.parse_args()
    run(args.quick, args.use_flash, args.big, cpu=args.cpu, tokenizer_type=args.tokenizer, vocab_size=args.vocab_size, data_path=args.data)

if __name__ == "__main__":
    main() # 如果是主程序，调用 main