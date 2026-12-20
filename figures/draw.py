"""Regenerate the README figures with Python 3.9+ (standard library only)."""

import csv
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent
with (OUT.parent / "acceptance/results/summary.csv").open(encoding="utf-8") as f:
    results = {(r["case"], r["ref"]): r for r in csv.DictReader(f) if r["phase"] == "cold"}

ink, sub, rule = "#142944", "#465d78", "#dae4ef"
teal, mint, blue, pale = "#00765f", "#d6f4e9", "#2054a1", "#e6efff"
amber, paper = "#a14a11", "#f6f9fc"
svg = []


def rect(x, y, w, h, fill, radius=0):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')


def label(x, y, value, size=21, fill=ink, weight=500, anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
               f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')


def start(height, heading, note):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
               f'viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc">'
               f'<title id="title">{heading}</title><desc id="desc">{note}</desc>'
               '<g font-family="Inter,Arial,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif">')
    rect(0, 0, 1120, height, "#ffffff")
    rect(0, 0, 1120, 5, teal)
    label(32, 50, heading, 30, ink, 700)
    label(32, 84, note, 20, sub)


def save(name):
    (OUT / (name + ".svg")).write_bytes(("\n".join(svg) + "\n</g></svg>\n").encode())


start(434, "下一块的 PLE 权重，在哪一步准备好？",
      "沿每行从左向右读。蓝色表示读取 SSD，绿色表示把权重行恢复到模型需要的顺序。")
label(34, 137, "实现", 20, sub, 600)
label(410, 137, "GPU 计算第 N 块时 · CPU 后台线程", 20, sub, 600, "middle")
label(862, 137, "第 N+1 块开始时 · CPU 推理线程", 20, sub, 600, "middle")


def box(x, y, w, s, bg=paper, fg=sub):
    rect(x, y, w, 56, bg, 8)
    label(x + w / 2, y + 36, s, 21, fg, 600, "middle")


for i, title in enumerate(["官方 main", "原版 #66941", "本补丁 packed"]):
    y = 158 + 71 * i
    label(34, y + 36, title, 22, teal if i == 2 else ink, 700)
    label(635, y + 37, "→", 30, sub, 500, "middle")
    if i == 0:
        box(218, y, 388, "不预取")
        box(664, y, 198, "按需缓冲读取", pale, blue)
        box(870, y, 216, "重排权重行", mint, teal)
    elif i == 1:
        box(218, y, 388, "io_uring 预取", pale, blue)
        box(664, y, 198, "匹配行 ID")
        box(870, y, 216, "重排权重行", mint, teal)
    else:
        box(218, y, 210, "Linux AIO 预取", pale, blue)
        box(436, y, 170, "重排权重行", mint, teal)
        box(664, y, 198, "核对行 ID")
        box(870, y, 216, "连续复制")
rect(34, 376, 1052, 1, rule)
label(34, 411, "图中假设预取完全命中。三种路径最终都把按序排列的权重传给 GPU。方框宽度不代表耗时。", 19, sub)
save("workflow")

start(438, "128K 输入，首个 token 需要等多久？",
      "Qwen4-35B-A3B  ·  BF16  ·  双 A800 80 GB  ·  本地 NVMe  ·  冷页单请求  ·  耗时越短越好")
rows = [
    ("官方 main", "按需缓冲读取", "main", "#627792"),
    ("原版 #66941", "io_uring 预取", "pr", blue),
    ("本补丁 async", "Linux AIO 预取", "async", "#4676b9"),
    ("本补丁 packed", "Linux AIO 预取 + 后台重排", None, teal),
]
for i, (title, note, key, color) in enumerate(rows):
    y = 116 + 68 * i
    v = float(results["128k", key or "main"]["ref_ms" if key else "packed_ms"]) / 1000
    label(34, y + 13, title, 22, ink if key else teal, 700)
    label(34, y + 40, note, 18, sub)
    rect(310, y, 658, 35, paper, 5)
    rect(310, y, round(v * 47, 2), 35, color, 5)
    label(1086, y + 26, f"{v:.2f} s", 26, color, 700, "end")
rect(34, 387, 1052, 1, rule)
label(34, 420, "每种配置取 18 次 TTFT 的中位数。最后两行使用相同读取器和预取策略，只改变重排位置。", 19, sub)
save("latency")

start(484, "只移动重排工作，哪些输入能受益？",
      "同一补丁的 packed 对比 async  ·  单请求冷页  ·  圆点为配对省时中位数，横线为 95% 自助法区间")
left, scale = 258, 79
for n in range(-1, 8):
    x = left + n * scale
    rect(x, 139, 2 if n == 0 else 1, 283, "#91a7bf" if n == 0 else rule)
    label(x, 125, f"{n}%", 17, sub, 600, "middle")
label(34, 125, "输入", 18, sub, 600)
label(950, 125, "省时", 18, sub, 600, "end")
label(1084, 125, "更快组数", 18, sub, 600, "end")
for i, n in enumerate([2, 8, 16, 32, 64, 128]):
    r = results[f"{n}k", "async"]
    value, lo, hi = (float(r[k]) for k in ("pct", "lo", "hi"))
    assert lo <= value <= hi and int(r["pairs"]) == 18
    y = 159 + i * 48
    color = teal if lo > 0 else amber
    label(34, y + 7, f"{n}K", 21, ink, 700)
    a, b, c = [round(left + v * scale, 2) for v in (lo, hi, value)]
    rect(a, y - 2, round(b - a, 2), 4, color, 2)
    for x in (a, b):
        rect(x - 1, y - 8, 2, 16, color)
    svg.append(f'<circle cx="{c}" cy="{y}" r="8" fill="{color}"/>')
    label(950, y + 7, f"{value:+.2f}%", 21, color, 700, "end")
    label(1084, y + 7, f'{r["wins"]}/{r["pairs"]}', 21, ink, 600, "end")
rect(34, 432, 1052, 1, rule)
label(34, 464, "正值代表后台重排更快。2K、8K 的区间都跨过零，这两组未观察到稳定收益。", 19, sub)
save("packing")
