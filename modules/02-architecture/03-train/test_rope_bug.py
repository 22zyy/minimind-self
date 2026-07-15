import torch
import math

# ========== 直接从训练文件复制修复后的实现 ==========
def precompute_rope_fixed(dim, max_seq_len, rope_base=10000.0):
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float)
    freqs = torch.outer(t, freqs)
    cos = torch.repeat_interleave(freqs.cos(), 2, dim=-1)
    sin = torch.repeat_interleave(freqs.sin(), 2, dim=-1)
    return cos, sin

def apply_rope_fixed(q, k, cos, sin):
    def rotate_half(x):
        rotated = torch.zeros_like(x)
        rotated[..., 0::2] = -x[..., 1::2]
        rotated[..., 1::2] = x[..., 0::2]
        return rotated
    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin
    return q_embed, k_embed


# ========== 旧的 buggy 实现（保留作对比）==========
def precompute_rope_buggy(dim, max_seq_len, rope_base=10000.0):
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float)
    freqs = torch.outer(t, freqs)
    return torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1), \
           torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)

def apply_rope_buggy(q, k, cos, sin):
    def rotate_half(x):
        return torch.cat([-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]], dim=-1)
    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin
    return q_embed, k_embed


# ========== 数学验证 ==========
def test_rope_mathematically():
    """用小维度验证：标准 RoPE 是相邻两维组成二维向量旋转"""
    dim = 4
    max_seq_len = 3
    pos = 2

    base = 10000.0
    freq0 = pos / (base ** (0 / dim))
    freq1 = pos / (base ** (2 / dim))
    cos0, sin0 = math.cos(freq0), math.sin(freq0)
    cos1, sin1 = math.cos(freq1), math.sin(freq1)

    q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])

    # 标准 RoPE 数学期望：(q0,q1) 旋转 freq0，(q2,q3) 旋转 freq1
    expected_0 = 1.0 * cos0 - 2.0 * sin0
    expected_1 = 1.0 * sin0 + 2.0 * cos0
    expected_2 = 3.0 * cos1 - 4.0 * sin1
    expected_3 = 3.0 * sin1 + 4.0 * cos1
    expected = torch.tensor([[[[expected_0, expected_1, expected_2, expected_3]]]])

    # 测试修复后的实现
    cos_f, sin_f = precompute_rope_fixed(dim, max_seq_len)
    cos_f = cos_f[pos].view(1, 1, 1, dim)
    sin_f = sin_f[pos].view(1, 1, 1, dim)
    q_f, _ = apply_rope_fixed(q.clone(), q.clone(), cos_f, sin_f)

    # 测试 buggy 实现
    cos_b, sin_b = precompute_rope_buggy(dim, max_seq_len)
    cos_b = cos_b[pos].view(1, 1, 1, dim)
    sin_b = sin_b[pos].view(1, 1, 1, dim)
    q_b, _ = apply_rope_buggy(q.clone(), q.clone(), cos_b, sin_b)

    print("=" * 60)
    print("数学验证 RoPE 实现")
    print("=" * 60)
    print(f"输入 q:     {q.squeeze().tolist()}")
    print(f"期望结果:   {expected.squeeze().tolist()}")
    match_fix = torch.allclose(q_f, expected, atol=1e-5)
    match_bug = torch.allclose(q_b, expected, atol=1e-5)
    print(f"修复后:     {q_f.squeeze().tolist()}  {'✓ 匹配' if match_fix else '✗ 不匹配'}")
    print(f"旧 buggy:   {q_b.squeeze().tolist()}  {'✓ 匹配' if match_bug else '✗ 不匹配'}")
    print()

    # --- 相对位置不变性测试 ---
    print("=" * 60)
    print("相对位置不变性测试（RoPE 核心特性）")
    print("=" * 60)
    dim = 8
    max_seq_len = 20
    cos_f, sin_f = precompute_rope_fixed(dim, max_seq_len)
    cos_b, sin_b = precompute_rope_buggy(dim, max_seq_len)

    q_vec = torch.randn(1, 1, 1, dim)
    k_vec = torch.randn(1, 1, 1, dim)

    for impl_name, (cos_t, sin_t, apply_fn) in {
        "修复后 RoPE": (cos_f, sin_f, apply_rope_fixed),
        "旧 buggy": (cos_b, sin_b, apply_rope_buggy),
    }.items():
        print(f"\n--- {impl_name} ---")
        results = []
        for offset in [3, 5, 7]:
            scores = []
            for pos_a in range(0, max_seq_len - offset - 1, 5):
                pos_b = pos_a + offset
                ca = cos_t[pos_a].view(1, 1, 1, dim)
                sa = sin_t[pos_a].view(1, 1, 1, dim)
                cb = cos_t[pos_b].view(1, 1, 1, dim)
                sb = sin_t[pos_b].view(1, 1, 1, dim)
                q_rot, _ = apply_fn(q_vec.clone(), k_vec.clone(), ca, sa)
                _, k_rot = apply_fn(q_vec.clone(), k_vec.clone(), cb, sb)
                score = (q_rot * k_rot).sum(-1).item()
                scores.append(score)
            std = torch.tensor(scores).std().item()
            mean = torch.tensor(scores).mean().item()
            ok = "✓" if std < 1e-5 else "✗"
            print(f"  offset={offset}: mean={mean:.6f}, std={std:.6f}  {ok}")
            results.append(std)
        max_std = max(results)
        status = "✓ RoPE 有效" if max_std < 1e-5 else "✗ ROPE 失效"
        print(f"  最大 std: {max_std:.6f}  {status}")

    print()
    print("=" * 60)
    print("修复总结")
    print("=" * 60)
    print("修复了两处：")
    print("1. precompute_rope: 用 torch.repeat_interleave(cos/sin, 2) 代替")
    print("   torch.cat([cos, cos]) —— 使相邻两维共享同一频率")
    print("2. apply_rope.rotate_half: 改为相邻两维交换 (x0,x1,x2,x3) -> (-x1,x0,-x3,x2)")
    print("   代替原来的前后两半整体交换")
    print()
    print("现在 RoPE 符合标准实现：相邻两维 (x_{2i}, x_{2i+1}) 组成二维向量，")
    print("共享第 i 个频率，正确实现旋转位置编码。")


if __name__ == "__main__":
    test_rope_mathematically()