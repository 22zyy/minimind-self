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