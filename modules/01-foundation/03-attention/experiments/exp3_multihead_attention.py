"""
🎯 Multi-Head Attention 详解
==============================

Attention 是 Transformer 的灵魂，让模型能"关注"输入中的重要部分。

核心思想：当模型处理一个词时，需要参考上下文中的其他词
例如：
  "The animal didn't cross the street because it was too tired."

  当处理 "it" 时，模型应该关注 "animal"（高注意力权重）
  而不是 "street"（低注意力权重）

MiniMind 使用的是 **Grouped Query Attention (GQA)**：
- Query 头：8 个（num_attention_heads）
- Key/Value 头：2 个（num_key_value_heads）
- 每 4 个 Q 共享 1 对 K/V（节省内存和计算）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# 简化版 Attention 类（基于 model_minimind.py:150-222）
# ============================================================
class SimplifiedAttention(nn.Module):
    """
    简化的注意力机制，去掉了一些细节便于理解核心逻辑
    """
    def __init__(self, hidden_size=512, num_heads=8, num_kv_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads  # 每个头的维度
        self.n_rep = num_heads // num_kv_heads    # KV 重复次数

        # 三个投影矩阵：Q, K, V
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)

        # 输出投影
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

    def forward(self, x):
        """
        x: [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len, _ = x.shape

        # 步骤 1: 投影到 Q, K, V
        # TODO(human)
        xq = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        xk = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        xv = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
#       [batch, seq_len, 64]          # 64 = 4头 × 16维，混在一起
#       ↓ .view(batch, seq_len, 4, 16)
#       [batch, seq_len, 4, 16]       # 头和维度分开了！
#       ↓ .transpose(1, 2)
#       [batch, 4, seq_len, 16]       # 把"头"维度放到前面，方便并行计算

        # GQA: 扩展 K/V 以匹配 Q 的头数
        if self.n_rep > 1:
            xk = xk[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.n_rep, seq_len, self.head_dim).reshape(batch_size, self.num_heads, seq_len, self.head_dim)
            xv = xv[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.n_rep, seq_len, self.head_dim).reshape(batch_size, self.num_heads, seq_len, self.head_dim)
        #  xk[:, :, None, :, :] None 等价于 torch.unsqueeze，就是在那个位置插入一个大小为 1 的新维度：
        # expand不真正复制内存，而是告诉Pytorch把这个维度当成了n_rep个头来处理。并且expand只能在维度为1的地方使用。
        # reshape再把它们拉平为 [batch, num_heads, seq_len, head_dim]

        # 完整流程图
        # xk: [1, 2, 5, 16]           ← 2个KV头
        #         │
        #         │ [:, :, None, :, :]
        #         ▼
        #     [1, 2, 1, 5, 16]         ← 插入复制维度
        #         │
        #         │ .expand(1, 2, 2, 5, 16)
        #         ▼
        #     [1, 2, 2, 5, 16]         ← 每个KV头复制2份
        #         │
        #         │ .reshape(1, 4, 5, 16)
        #         ▼
        #     [1, 4, 5, 16]            ← 变成4个头，匹配Q！

        print(f"\n" + "="*60)
        print("📊 Attention 计算流程")
        print("="*60)
        print(f"输入形状: {x.shape}")
        print(f"Q 形状: {xq.shape}")
        print(f"K 形状: {xk.shape}")
        print(f"V 形状: {xv.shape}")

        # 步骤 2: 计算注意力分数
        # scores = Q @ K^T / sqrt(head_dim)
        scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # scores = xq @ xk.transpose(-2, -1) # 不做缩放因子
        print(f"\n注意力分数形状: {scores.shape}")
        print(f"分数范围: [{scores.min().item():.2f}, {scores.max().item():.2f}]")

        # 步骤 3: Causal Mask（因果掩码，确保只能看到之前的词）
        # 创建上三角矩阵，对角线以上设为 -inf
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf")),
            diagonal=1
        ).to(scores.device)
        scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)

        # 步骤 4: Softmax 归一化（得到注意力权重）
        attn_weights = F.softmax(scores, dim=-1)
        print(f"\n注意力权重形状: {attn_weights.shape}")
        print(f"权重之和（每行应该=1）: {attn_weights[0, 0, 0].sum().item():.4f}")

        # 步骤 5: 加权求和
        output = attn_weights @ xv
        print(f"\n加权后输出: {output.shape}")

        # 步骤 6: 合并多头 + 输出投影
        output = output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        output = self.o_proj(output)
        print(f"最终输出: {output.shape}")

        return output, attn_weights


# ============================================================
# 🔀 Cross-Attention（交叉注意力）
# ============================================================
class CrossAttention(nn.Module):
    """交叉注意力：Q 来自一个输入，K/V 来自另一个输入
    典型场景：翻译中 Decoder 用 Cross-Attention 查看 Encoder 输出
    关键区别：无因果掩码（源序列完整可见），Q/KV 长度可不同
    """
    def __init__(self, hidden_size=64, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

    def forward(self, x, encoder_output):
        batch_size, q_len, _ = x.shape
        _, kv_len, _ = encoder_output.shape
        xq = self.q_proj(x).view(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        xk = self.k_proj(encoder_output).view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        xv = self.v_proj(encoder_output).view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 无因果掩码：encoder 的所有位置都可见
        attn_weights = F.softmax(scores, dim=-1)
        output = (attn_weights @ xv).transpose(1, 2).reshape(batch_size, q_len, -1)
        output = self.o_proj(output)
        return output, attn_weights


# ============================================================
# 🪟 Sliding Window Attention（滑动窗口注意力）
# ============================================================
class SlidingWindowAttention(nn.Module):
    """滑动窗口注意力：每个位置只看附近 window_size 个位置
    复杂度从 O(n²) 降到 O(n×W)，多层堆叠可扩大感受野
    """
    def __init__(self, hidden_size=64, num_heads=4, window_size=3):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.window_size = window_size
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        xq = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        xk = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        xv = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 滑动窗口掩码：位置 i 只能看到 [i-W+1, i]
        mask = torch.full((seq_len, seq_len), float("-inf"))
        for i in range(seq_len):
            start = max(0, i - self.window_size + 1)
            mask[i, start:i+1] = 0.0
        scores = scores + mask.unsqueeze(0).unsqueeze(0)
        attn_weights = F.softmax(scores, dim=-1)
        output = (attn_weights @ xv).transpose(1, 2).reshape(batch_size, seq_len, -1)
        output = self.o_proj(output)
        return output, attn_weights, mask


# ============================================================
# 🌐 Sparse Attention（稀疏注意力）
# ============================================================
class SparseAttention(nn.Module):
    """稀疏注意力：Local + Global + Random 三种连接
    Local:  每个位置看附近 W 个位置（局部精度）
    Global: 指定位置（如 [CLS]）可看所有位置（全局视野）
    Random: 随机连接远处位置（打破信息孤立）
    """
    def __init__(self, hidden_size=64, num_heads=4, window_size=2,
                 global_tokens=None, num_random=1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.window_size = window_size
        self.global_tokens = global_tokens or [0]
        self.num_random = num_random
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

    def _build_mask(self, seq_len):
        mask = torch.full((seq_len, seq_len), float("-inf"))
        mask_type = torch.zeros(seq_len, seq_len, dtype=torch.long)
        for i in range(seq_len):
            # Local 窗口
            start = max(0, i - self.window_size + 1)
            mask[i, start:i+1] = 0.0
            mask_type[i, start:i+1] = 1
            # Global: 所有位置都能看到 global token
            for g in self.global_tokens:
                if g <= i and mask[i, g] != 0.0:
                    mask[i, g] = 0.0
                    mask_type[i, g] = 2
            # Global token 自身能看到所有之前的位置
            if i in self.global_tokens:
                for j in range(i+1):
                    if mask[i, j] != 0.0:
                        mask[i, j] = 0.0
                        mask_type[i, j] = 2
            # Random: 随机连接窗口外的远处位置
            far = [j for j in range(max(0, i - self.window_size + 1))]
            if far and self.num_random > 0:
                n = min(self.num_random, len(far))
                chosen = torch.randperm(len(far))[:n].tolist()
                for idx in chosen:
                    if mask[i, far[idx]] != 0.0:
                        mask[i, far[idx]] = 0.0
                        mask_type[i, far[idx]] = 3
        return mask, mask_type

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        xq = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        xk = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        xv = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask, mask_type = self._build_mask(seq_len)
        scores = scores + mask.unsqueeze(0).unsqueeze(0)
        attn_weights = F.softmax(scores, dim=-1)
        output = (attn_weights @ xv).transpose(1, 2).reshape(batch_size, seq_len, -1)
        output = self.o_proj(output)
        return output, attn_weights, mask_type


# ============================================================
# 🧪 可视化示例：观察注意力权重
# ============================================================
def visualize_attention_pattern():
    """
    可视化一个简单例子的注意力模式
    """
    print("\n" + "="*60)
    print("🔍 注意力模式可视化")
    print("="*60)

    # 创建一个小的注意力层
    attn = SimplifiedAttention(hidden_size=64, num_heads=4, num_kv_heads=2)
    attn.eval()

    # 创建一个短序列
    batch_size = 1
    seq_len = 5
    x = torch.randn(batch_size, seq_len, 64)

    # 前向传播
    with torch.no_grad():
        output, attn_weights = attn(x)

    # 打印第一个头的注意力权重矩阵
    print("\n📋 第 0 个头的注意力权重矩阵:")
    print("   (行=查询位置, 列=键位置)")
    print()
    weights = attn_weights[0, 0].cpu().numpy()  # [seq_len, seq_len]

    # 打印表头
    print("     ", end="")
    for j in range(seq_len):
        print(f"  K{j}  ", end="")
    print()

    # 打印每一行
    for i in range(seq_len):
        print(f"  Q{i} ", end="")
        for j in range(seq_len):
            if j > i:  # 因果掩码区域
                print("  ---  ", end="")
            else:
                print(f"{weights[i, j]:6.3f}", end=" ")
        print()

    print("\n💡 观察:")
    print("  1. 对角线右上方全是 --- (因果掩码，不能看到未来)")
    print("  2. 每行权重加起来 = 1.0 (归一化)")
    print("  3. 越靠近对角线，权重通常越大（局部性）")

def compare_gqa_mqa():
    # 创建 GQA 和 MQA 的注意力层
    gqa = SimplifiedAttention(hidden_size=64, num_heads=4, num_kv_heads=2)
    mqa = SimplifiedAttention(hidden_size=64, num_heads=4, num_kv_heads=1)

    x = torch.randn(1, 5, 64)

    # 前向传播
    with torch.no_grad():
        gqa_output, gqa_attn_weights = gqa(x)
        mqa_output, mqa_attn_weights = mqa(x)

    # 打印输出形状
    print("\n" + "="*60)
    print("🔍 GQA vs MQA 输出形状对比")
    print(f"GQA 输出形状: {gqa_output.shape}")
    print(f"MQA 输出形状: {mqa_output.shape}")


    # 打印注意力权重形状
    print(f"GQA 注意力权重形状:\n {gqa_attn_weights.shape}")
    print(f"MQA 注意力权重形状:\n {mqa_attn_weights.shape}")

    # 对比注意力权重
    print("\n📊 注意力权重对比 (第 0 个头):")
    print(f"GQA 注意力权重: {gqa_attn_weights[0, 0]}")
    print(f"MQA 注意力权重: {mqa_attn_weights[0, 0]}") 
    print("\n")


# ============================================================
# 🎨 matplotlib 可视化：不同头的注意力模式
# ============================================================
def visualize_all_heads():
    """
    用 matplotlib 热力图可视化每个头的注意力模式
    对比 GQA 和 MQA 的多头多样性
    """
    num_heads = 4
    seq_len = 8
    hidden_size = 64

    positions = torch.arange(seq_len).float().unsqueeze(1)
    x = torch.sin(positions * torch.linspace(0.5, 2.0, hidden_size)).unsqueeze(0)

    gqa = SimplifiedAttention(hidden_size=hidden_size, num_heads=num_heads, num_kv_heads=2)
    mqa = SimplifiedAttention(hidden_size=hidden_size, num_heads=num_heads, num_kv_heads=1)
    gqa.eval()
    mqa.eval()

    with torch.no_grad():
        _, gqa_weights = gqa(x)
        _, mqa_weights = mqa(x)

    fig, axes = plt.subplots(2, num_heads, figsize=(4 * num_heads, 8))
    fig.suptitle('Multi-Head Attention Patterns: GQA vs MQA', fontsize=16, y=0.98)

    for i in range(num_heads):
        gqa_mat = gqa_weights[0, i].cpu().numpy()
        mqa_mat = mqa_weights[0, i].cpu().numpy()

        ax = axes[0, i]
        im = ax.imshow(gqa_mat, cmap='Blues', vmin=0, vmax=1)
        ax.set_title(f'GQA Head {i}', fontsize=12)
        ax.set_xlabel('Key Position')
        if i == 0:
            ax.set_ylabel('Query Position')
        for r in range(seq_len):
            for c in range(seq_len):
                if c <= r:
                    ax.text(c, r, f'{gqa_mat[r, c]:.2f}', ha='center', va='center', fontsize=6, color='white' if gqa_mat[r, c] > 0.5 else 'black')

        ax = axes[1, i]
        ax.imshow(mqa_mat, cmap='Blues', vmin=0, vmax=1)
        ax.set_title(f'MQA Head {i}', fontsize=12)
        ax.set_xlabel('Key Position')
        if i == 0:
            ax.set_ylabel('Query Position')
        for r in range(seq_len):
            for c in range(seq_len):
                if c <= r:
                    ax.text(c, r, f'{mqa_mat[r, c]:.2f}', ha='center', va='center', fontsize=6, color='white' if mqa_mat[r, c] > 0.5 else 'black')

    fig.colorbar(im, ax=axes, shrink=0.6, label='Attention Weight')
    plt.tight_layout()
    plt.savefig('/home/flor/minimind-notes/modules/01-foundation/03-attention/experiments/attention_heads.png', dpi=150, bbox_inches='tight')
    print("\n🎨 热力图已保存到 attention_heads.png")

    gqa_sims = []
    mqa_sims = []
    for i in range(num_heads):
        for j in range(i + 1, num_heads):
            gqa_sim = F.cosine_similarity(gqa_weights[0, i].flatten().unsqueeze(0), gqa_weights[0, j].flatten().unsqueeze(0)).item()
            mqa_sim = F.cosine_similarity(mqa_weights[0, i].flatten().unsqueeze(0), mqa_weights[0, j].flatten().unsqueeze(0)).item()
            gqa_sims.append(gqa_sim)
            mqa_sims.append(mqa_sim)

    print(f"\n📊 头间余弦相似度:")
    print(f"   GQA 平均: {np.mean(gqa_sims):.4f}")
    print(f"   MQA 平均: {np.mean(mqa_sims):.4f}")
    print(f"   → MQA 头间相似度更高 = 多样性更低")


# ============================================================
# 🔀 Cross-Attention 演示
# ============================================================
def demo_cross_attention():
    """翻译场景：中文→英文的 Cross-Attention
    构造对齐的嵌入：语义对应的词共享相似的向量基，
    这样点积后对齐词对的注意力权重会更高
    """
    print("\n" + "="*60)
    print("🔀 Cross-Attention 演示：翻译场景")
    print("="*60)

    source_tokens = ["wo", "xihuan", "mao"]
    target_tokens = ["I", "like", "cats"]

    # 构造对齐嵌入：base 向量相同 + 小噪声 → 对齐词对点积更高
    torch.manual_seed(42)
    base = torch.randn(3, 64)
    source_x = (base + torch.randn(3, 64) * 0.1).unsqueeze(0)
    target_x = (base + torch.randn(3, 64) * 0.1).unsqueeze(0)

    cross_attn = CrossAttention(hidden_size=64, num_heads=4)
    cross_attn.eval()

    with torch.no_grad():
        _, attn_weights = cross_attn(target_x, source_x)

    avg_weights = attn_weights[0].mean(dim=0).cpu().numpy()

    print(f"\n源语言 (Encoder): {source_tokens}")
    print(f"目标语言 (Decoder): {target_tokens}")
    print(f"\n平均注意力权重 (4个头取平均):")
    print(f"{'':>8}", end="")
    for t in source_tokens:
        print(f"{t:>8}", end="")
    print()
    for i, tt in enumerate(target_tokens):
        print(f"{tt:>8}", end="")
        for j in range(len(source_tokens)):
            print(f"{avg_weights[i,j]:8.3f}", end="")
        print()

    print(f"\n💡 对角线权重最高 → 语义对齐的词互相吸引")
    print(f"   'wo'↔'I', 'xihuan'↔'like', 'mao'↔'cats'")
    print(f"   关键区别：无因果掩码，每个目标词都能看到所有源词")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(avg_weights, cmap='YlOrRd', vmin=0)
    ax.set_xticks(range(len(source_tokens)))
    ax.set_yticks(range(len(target_tokens)))
    ax.set_xticklabels(source_tokens, fontsize=12)
    ax.set_yticklabels(target_tokens, fontsize=12)
    ax.set_xlabel('Source (Encoder)', fontsize=12)
    ax.set_ylabel('Target (Decoder)', fontsize=12)
    ax.set_title('Cross-Attention: Translation Alignment', fontsize=14)
    for i in range(len(target_tokens)):
        for j in range(len(source_tokens)):
            ax.text(j, i, f'{avg_weights[i,j]:.3f}', ha='center', va='center', fontsize=11,
                    color='white' if avg_weights[i,j] > avg_weights.max()*0.7 else 'black')
    fig.colorbar(im, label='Attention Weight')
    plt.tight_layout()
    save_path = '/home/flor/minimind-notes/modules/01-foundation/03-attention/experiments/cross_attention.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n🎨 热力图已保存到 cross_attention.png")


# ============================================================
# 🪟 Sliding Window Attention 演示
# ============================================================
def demo_sliding_window_attention():
    """对比 Full Causal Mask vs Sliding Window Mask
    用文本+热力图展示窗口如何限制每个位置的视野
    """
    print("\n" + "="*60)
    print("🪟 Sliding Window Attention 演示")
    print("="*60)

    seq_len = 8
    window_size = 3
    tokens = [f"T{i}" for i in range(seq_len)]

    torch.manual_seed(42)
    x = torch.randn(1, seq_len, 64)

    sw_attn = SlidingWindowAttention(hidden_size=64, num_heads=4, window_size=window_size)
    sw_attn.eval()

    with torch.no_grad():
        _, sw_weights, sw_mask = sw_attn(x)

    # 构造 Full Causal Mask 用于对比
    full_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)

    print(f"\n窗口大小 W = {window_size}")
    print(f"\n📋 掩码对比 (█=可见, ·=遮蔽):")
    print(f"{'':>12} Full Causal              Sliding Window (W={window_size})")
    for i in range(seq_len):
        line = f"  Q{i} ({tokens[i]:>2})  "
        for j in range(seq_len):
            line += "█ " if full_mask[i, j] == 0 else "· "
        line += "    "
        for j in range(seq_len):
            line += "█ " if sw_mask[i, j] == 0 else "· "
        print(line)

    print(f"\n💡 观察:")
    print(f"   Full: Q7 可以看 T0~T7 (8个位置, O(n²))")
    print(f"   SW:   Q7 只能看 T5~T7 (3个位置, O(n×W))")
    print(f"   多层堆叠后感受野 = 层数 × 窗口大小")

    full_mask_vis = (full_mask == 0).float().numpy()
    sw_mask_vis = (sw_mask == 0).float().numpy()
    sw_avg = sw_weights[0].mean(dim=0).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].imshow(full_mask_vis, cmap='Greys_r', vmin=0, vmax=1)
    axes[0].set_title('Full Causal Mask', fontsize=12)
    axes[0].set_xlabel('Key Position'); axes[0].set_ylabel('Query Position')

    axes[1].imshow(sw_mask_vis, cmap='Greys_r', vmin=0, vmax=1)
    axes[1].set_title(f'Sliding Window Mask (W={window_size})', fontsize=12)
    axes[1].set_xlabel('Key Position'); axes[1].set_ylabel('Query Position')

    im = axes[2].imshow(sw_avg, cmap='Blues', vmin=0)
    axes[2].set_title(f'Sliding Window Attention (W={window_size})', fontsize=12)
    axes[2].set_xlabel('Key Position'); axes[2].set_ylabel('Query Position')
    fig.colorbar(im, ax=axes[2], shrink=0.8, label='Attention Weight')

    plt.suptitle('Sliding Window vs Full Causal Attention', fontsize=14, y=1.02)
    plt.tight_layout()
    save_path = '/home/flor/minimind-notes/modules/01-foundation/03-attention/experiments/sliding_window_attention.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n🎨 热力图已保存到 sliding_window_attention.png")


# ============================================================
# 🌐 Sparse Attention 演示
# ============================================================
def demo_sparse_attention():
    """稀疏注意力：Local + Global + Random
    场景：文档分类，[CLS] 需要全局视野，其他 token 主要看局部
    """
    print("\n" + "="*60)
    print("🌐 Sparse Attention 演示")
    print("="*60)

    seq_len = 8
    tokens = ["[CLS]"] + [f"T{i}" for i in range(1, seq_len)]
    global_tokens = [0]

    torch.manual_seed(42)
    x = torch.randn(1, seq_len, 64)

    sparse_attn = SparseAttention(
        hidden_size=64, num_heads=4,
        window_size=2, global_tokens=global_tokens, num_random=1
    )
    sparse_attn.eval()

    with torch.no_grad():
        _, sparse_weights, mask_type = sparse_attn(x)

    type_names = {0: "·", 1: "L", 2: "G", 3: "R"}
    print(f"\n📋 连接类型 (L=Local, G=Global, R=Random, ·=遮蔽):")
    print(f"{'':>10}", end="")
    for t in tokens:
        print(f"{t:>6}", end="")
    print()
    for i in range(seq_len):
        print(f"  {tokens[i]:>6}  ", end="")
        for j in range(seq_len):
            print(f"  {type_names[mask_type[i,j].item()]:>3}", end="")
        print()

    print(f"\n💡 观察:")
    print(f"   [CLS] (Q0) 可以看所有位置 → 全局信息汇聚点")
    print(f"   其他位置: 主要看局部(L) + 偶尔看 [CLS](G) + 随机远处(R)")
    print(f"   → 兼顾局部精度和全局视野，复杂度接近 O(n×W)")

    colors = {
        0: [0.95, 0.95, 0.95],
        1: [0.55, 0.75, 1.0],
        2: [1.0, 0.55, 0.55],
        3: [0.55, 1.0, 0.55],
    }
    color_map = np.zeros((seq_len, seq_len, 3))
    for i in range(seq_len):
        for j in range(seq_len):
            color_map[i, j] = colors[mask_type[i, j].item()]

    sparse_avg = sparse_weights[0].mean(dim=0).cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(color_map)
    axes[0].set_title('Sparse Mask Pattern', fontsize=12)
    axes[0].set_xlabel('Key Position'); axes[0].set_ylabel('Query Position')
    axes[0].set_xticks(range(seq_len)); axes[0].set_yticks(range(seq_len))
    axes[0].set_xticklabels(tokens, fontsize=9); axes[0].set_yticklabels(tokens, fontsize=9)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=colors[1], label='Local'),
        Patch(facecolor=colors[2], label='Global'),
        Patch(facecolor=colors[3], label='Random'),
        Patch(facecolor=colors[0], label='Masked'),
    ]
    axes[0].legend(handles=legend_elements, loc='upper right', fontsize=9)
    im = axes[1].imshow(sparse_avg, cmap='Blues', vmin=0)
    axes[1].set_title('Sparse Attention Weights', fontsize=12)
    axes[1].set_xlabel('Key Position'); axes[1].set_ylabel('Query Position')
    axes[1].set_xticks(range(seq_len)); axes[1].set_yticks(range(seq_len))
    axes[1].set_xticklabels(tokens, fontsize=9); axes[1].set_yticklabels(tokens, fontsize=9)
    fig.colorbar(im, ax=axes[1], shrink=0.8, label='Attention Weight')
    plt.suptitle('Sparse Attention: Local + Global + Random', fontsize=14, y=1.02)
    plt.tight_layout()
    save_path = '/home/flor/minimind-notes/modules/01-foundation/03-attention/experiments/sparse_attention.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n🎨 热力图已保存到 sparse_attention.png")


# ============================================================
# 📚 GQA (Grouped Query Attention) 解释
# ============================================================
def explain_gqa():
    print("\n" + "="*60)
    print("🔬 GQA vs MHA vs MQA 对比")
    print("="*60)

    print("\n1️⃣ **MHA (Multi-Head Attention)** - 传统方案")
    print("   Query 头: 8")
    print("   Key 头:   8")
    print("   Value 头: 8")
    print("   → 参数多，计算慢，但效果最好")

    print("\n2️⃣ **MQA (Multi-Query Attention)** - 极致压缩")
    print("   Query 头: 8")
    print("   Key 头:   1  ← 所有 Q 共享 1 个 K")
    print("   Value 头: 1  ← 所有 Q 共享 1 个 V")
    print("   → 参数少，推理快，但效果稍差")

    print("\n3️⃣ **GQA (Grouped Query Attention)** - MiniMind 的选择")
    print("   Query 头: 8")
    print("   Key 头:   2  ← 每 4 个 Q 共享 1 对 K/V")
    print("   Value 头: 2")
    print("   → 平衡效果和效率！")

    # 计算参数量对比
    hidden_size = 512
    head_dim = 64

    mha_params = 3 * 8 * (hidden_size * head_dim)  # Q, K, V 各 8 头
    mqa_params = 8 * (hidden_size * head_dim) + 2 * (hidden_size * head_dim)  # Q=8, K=1, V=1
    gqa_params = 8 * (hidden_size * head_dim) + 2 * 2 * (hidden_size * head_dim)  # Q=8, K=2, V=2

    print(f"\n📊 参数量对比（hidden_size={hidden_size}）:")
    print(f"   MHA: {mha_params:,} 参数  (100%)")
    print(f"   MQA: {mqa_params:,} 参数  ({mqa_params/mha_params*100:.1f}%)")
    print(f"   GQA: {gqa_params:,} 参数  ({gqa_params/mha_params*100:.1f}%)")
    print(f"   → GQA 节省了 {(1-gqa_params/mha_params)*100:.1f}% 的 KV 参数！")


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("🎯 Multi-Head Attention 深度解析")
    print("="*60)

    # 1. 基础流程演示
    visualize_attention_pattern()

    # 2. GQA 解释
    explain_gqa()

    print("\n" + "="*60)
    print("✅ 总结:")
    print("  - Attention 让模型能\"聚焦\"重要信息")
    print("  - 多头机制捕获不同类型的依赖关系")
    print("  - GQA 平衡效果和效率")
    print("  - Causal mask 确保自回归生成")
    print("="*60)

    # 3. 对比 GQA 和 MQA
    compare_gqa_mqa()

    # 4. matplotlib 可视化多头注意力
    visualize_all_heads()

    # 5. Cross-Attention 演示
    demo_cross_attention()

    # 6. Sliding Window Attention 演示
    demo_sliding_window_attention()

    # 7. Sparse Attention 演示
    demo_sparse_attention()