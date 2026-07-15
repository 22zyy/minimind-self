"""
Shakespeare 文本数据处理脚本

处理内容：
1. 移除 Project Gutenberg 的 header 和 footer（以 *** START / *** END 为标记）
2. 移除目录部分（Contents / THE SONNETS 等标题列表）
3. 规范化空白：合并多个空行、移除行尾空白、把 tabs 换成空格
4. 清理罕见/奇怪字符：™, •, …, 非 ASCII 控制字符等
5. （可选）把少见的 Unicode 字符（ç, æ, é 等）规范化成 ASCII 近似写法，以减小词表
   —— 这个做法可以用 --normalize-ascii 开关打开。默认关闭，保留原文。

处理完成后会在同目录生成 <原名>_cleaned.txt，供 train_shakespear_big.py 使用。

用法：
    python data_process_shakespear.py
    python data_process_shakespear.py --input data/shakespear.txt --output data/shakespear_cleaned.txt
    python data_process_shakespear.py --normalize-ascii
"""

import argparse
import re
import unicodedata
from pathlib import Path


# ---------- 文本清理工具 ----------

def strip_gutenberg_headers(text: str) -> str:
    """移除 Project Gutenberg 的 header 和 footer。"""
    # 常见的几种 header 标记
    start_patterns = [
        r"\*\*\* START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*",
        r"START OF THIS PROJECT GUTENBERG EBOOK",
    ]
    end_patterns = [
        r"\*\*\* END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*",
        r"END OF THIS PROJECT GUTENBERG EBOOK",
        r"End of (?:the )?Project Gutenberg",
    ]

    start_idx = 0
    for pat in start_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            start_idx = m.end()
            break

    end_idx = len(text)
    for pat in end_patterns:
        m = re.search(pat, text[start_idx:], flags=re.IGNORECASE)
        if m:
            end_idx = start_idx + m.start()
            break

    stripped = text[start_idx:end_idx]
    # 再把可能残留的 Project Gutenberg 大段说明文本（常见于文本开头的几行）清理掉
    lines = stripped.splitlines()
    # 跳过开头的明显非正文行（连续出现 Project Gutenberg / Produced by 之类）
    skip_until = 0
    for i, line in enumerate(lines[:50]):
        stripped_line = line.strip()
        # 如果这一行提到 Project Gutenberg 且不是正文，跳过
        if re.search(r"Project Gutenberg|Produced by|Prepared by|Transcribed from|This file was",
                     stripped_line, flags=re.IGNORECASE):
            skip_until = i + 1
        # 遇到看起来像正文的开始（如 "THE SONNETS" 这种全大写标题）就停止跳过
        elif re.match(r"^THE [A-Z ]+$", stripped_line) and len(stripped_line) > 5:
            break
    if skip_until > 0:
        lines = lines[skip_until:]

    return "\n".join(lines)


def strip_table_of_contents(text: str) -> str:
    """移除顶部目录。
    启发式：目录由一系列全大写书名组成，且行数在合理范围。
    我们找"Contents"之后、第一个像正文章节的标题之间的部分作为目录。"""
    lines = text.splitlines()

    content_start = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*CONTENTS\s*$", line.strip(), flags=re.IGNORECASE):
            content_start = i
            break
    if content_start is None:
        return text

    # 在 Contents 后面找目录的结束：目录每一行都是缩进 + 全大写标题。
    # 当遇到一行不是这种模式、且之前至少有几行全大写标题时，认为目录结束。
    title_like_count = 0
    content_end = None
    for j in range(content_start + 1, min(content_start + 200, len(lines))):
        line = lines[j].strip()
        if not line:
            continue
        # 全大写标题（允许夹杂少量小写标点）
        letters = [c for c in line if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) > 0.9:
            title_like_count += 1
            continue
        # 如果已经见过足够多的标题，并且这一行不像标题，则认为目录到此为止
        if title_like_count >= 5:
            content_end = j
            break

    if content_end is None:
        return text

    cleaned = lines[:content_start] + lines[content_end:]
    return "\n".join(cleaned)


def normalize_whitespace(text: str) -> str:
    """规范化空白：tabs -> 空格；行尾空白移除；连续 3+ 空行压缩为 2 空行。"""
    # 把 tab 换成 4 个空格
    text = text.replace("\t", "    ")
    # 行尾空白
    lines = [line.rstrip() for line in text.splitlines()]
    # 合并连续空行（最多保留 1 个空行）
    out_lines = []
    prev_blank = False
    for line in lines:
        is_blank = not line.strip()
        if is_blank and prev_blank:
            continue
        out_lines.append(line)
        prev_blank = is_blank
    return "\n".join(out_lines).strip() + "\n"


def strip_weird_chars(text: str) -> str:
    """移除明显是排版 artifact 的字符。
    - 控制字符（除 \n 外）
    - 典型的 OCR/排版 artifact：™, •, 等
    - 用常见等价形式替换：… -> ...
    """
    # 先把常见的 Unicode 标点转成 ASCII 近似
    replacements = {
        "\u2026": "...",   # …
        "\u2018": "'",     # '
        "\u2019": "'",     # '
        "\u201C": '"',     # "
        "\u201D": '"',     # "
        "\u2013": "-",     # –
        "\u2014": "--",    # —
        "\u2022": "*",     # •
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # 移除控制字符（\n, \r, \t 除外 —— \t 已在 normalize_whitespace 处理）
    cleaned_chars = []
    for ch in text:
        o = ord(ch)
        if o < 32 and ch not in ("\n", "\r"):
            continue  # 其它控制字符去掉
        if ch == "\r":
            continue
        if o == 0xAD:  # soft hyphen
            continue
        if o == 0xFEFF:  # BOM
            continue
        # 其它 TM 一类字符
        if ch in ("\u2122",):  # ™
            continue
        cleaned_chars.append(ch)
    return "".join(cleaned_chars)


def to_ascii_approx(text: str) -> str:
    """把常见带 accent 的拉丁字母换成 ASCII 近似。
    只在 --normalize-ascii 开关打开时调用。"""
    # 先做一些 unicodedata 无法完成的替换
    explicit = {
        "Æ": "AE",
        "æ": "ae",
        "Œ": "OE",
        "œ": "oe",
        "ß": "ss",
    }
    for old, new in explicit.items():
        text = text.replace(old, new)

    # 使用 NFKD 分解 + 过滤组合字符
    nfkd = unicodedata.normalize("NFKD", text)
    out = []
    for ch in nfkd:
        if unicodedata.category(ch).startswith("M"):
            continue  # 去掉 combining mark
        out.append(ch)
    return "".join(out)


# ---------- 主流程 ----------

def process(input_path: Path, output_path: Path, normalize_ascii: bool = False) -> None:
    print(f"📖 读取原始文件: {input_path}")
    raw = input_path.read_text(encoding="utf-8")
    print(f"  原始大小: {len(raw):,} 字符")

    text = strip_gutenberg_headers(raw)
    print(f"  移除 Gutenberg header/footer 后: {len(text):,} 字符")

    text = strip_table_of_contents(text)
    print(f"  移除目录后: {len(text):,} 字符")

    text = strip_weird_chars(text)
    print(f"  清理异常字符后: {len(text):,} 字符")

    if normalize_ascii:
        text = to_ascii_approx(text)
        print(f"  ASCII 规范化后: {len(text):,} 字符")

    text = normalize_whitespace(text)
    print(f"  空白规范化后: {len(text):,} 字符")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    print(f"✅ 已保存清理后文本: {output_path}")

    # 打印一些基本统计
    lines = text.splitlines()
    unique_chars = sorted(set(text))
    print(f"  总行数: {len(lines):,}")
    print(f"  唯一字符数: {len(unique_chars)}")
    print("  字符集: " + "".join(repr(c) if not c.isprintable() else c for c in unique_chars[:60])
          + (" ..." if len(unique_chars) > 60 else ""))


def main():
    here = Path(__file__).resolve().parent
    default_input = here / "data" / "shakespear.txt"
    default_output = here / "data" / "shakespear_cleaned.txt"

    parser = argparse.ArgumentParser(description="Shakespeare 文本清理")
    parser.add_argument("--input", type=str, default=str(default_input),
                        help="原始 txt 文件路径（UTF-8）")
    parser.add_argument("--output", type=str, default=str(default_output),
                        help="输出清理后 txt 文件路径")
    parser.add_argument("--normalize-ascii", action="store_true",
                        help="把带 accent 的拉丁字符、连字（Æ/œ/…）等规范化成 ASCII 近似")
    args = parser.parse_args()

    process(Path(args.input), Path(args.output), normalize_ascii=args.normalize_ascii)


if __name__ == "__main__":
    main()