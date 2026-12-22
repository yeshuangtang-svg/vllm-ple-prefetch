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
               '<g font-family="Arial,Helvetica,sans-serif">')
    rect(0, 0, 1120, height, "#ffffff")
    rect(0, 0, 1120, 5, teal)
    label(32, 50, heading, 30, ink, 700)
    label(32, 84, note, 18, sub)


def save(name):
    (OUT / (name + ".svg")).write_bytes(("\n".join(svg) + "\n</g></svg>\n").encode())


start(434, "When are the next chunk’s PLE rows ready?",
      "Read each row from left to right. Blue marks SSD reads. Green marks packing into model order.")
label(34, 137, "Method", 20, sub, 600)
label(410, 137, "CPU worker during GPU chunk N", 20, sub, 600, "middle")
label(874, 137, "Inference thread at chunk N+1", 20, sub, 600, "middle")


def box(x, y, w, s, bg=paper, fg=sub):
    rect(x, y, w, 56, bg, 8)
    label(x + w / 2, y + 36, s, 19, fg, 600, "middle")


for i, title in enumerate(["Upstream main", "PR #66941", "Patch · packed"]):
    y = 158 + 71 * i
    label(34, y + 36, title, 20, teal if i == 2 else ink, 700)
    label(635, y + 37, "→", 30, sub, 500, "middle")
    if i == 0:
        box(218, y, 388, "No prefetch")
        box(664, y, 198, "Buffered read", pale, blue)
        box(870, y, 216, "Pack rows", mint, teal)
    elif i == 1:
        box(218, y, 388, "io_uring prefetch", pale, blue)
        box(664, y, 198, "Match row IDs")
        box(870, y, 216, "Pack rows", mint, teal)
    else:
        box(218, y, 210, "Linux AIO prefetch", pale, blue)
        box(436, y, 170, "Pack rows", mint, teal)
        box(664, y, 198, "Verify row IDs")
        box(870, y, 216, "Contiguous copy")
rect(34, 376, 1052, 1, rule)
label(34, 411, "Full hit shown. Each path sends ordered rows to the GPU. Box widths do not represent time.", 19, sub)
save("workflow")

start(438, "Time to first token for a 128K prompt",
      "Qwen4-35B-A3B  ·  BF16  ·  2 × A800 80 GB  ·  Local NVMe  ·  Single request  ·  Cold pages  ·  Lower is better")
rows = [
    ("Upstream main", "Buffered read", "main", "#627792"),
    ("PR #66941", "io_uring prefetch", "pr", blue),
    ("Patch · async", "Linux AIO prefetch", "async", "#4676b9"),
    ("Patch · packed", "Linux AIO + worker packing", None, teal),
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
label(34, 420, "Median of 18 runs per mode. The last two rows differ only in which CPU thread packs the rows.", 19, sub)
save("latency")

start(484, "Which prompts benefit from background packing?",
      "Packed vs. async, one cold request. Dots show median paired savings. Bars show 95% bootstrap intervals.")
left, scale = 258, 79
for n in range(-1, 8):
    x = left + n * scale
    rect(x, 139, 2 if n == 0 else 1, 283, "#91a7bf" if n == 0 else rule)
    label(x, 125, f"{n}%", 17, sub, 600, "middle")
label(34, 125, "Prompt", 18, sub, 600)
label(950, 125, "Saved", 18, sub, 600, "end")
label(1084, 125, "Wins", 18, sub, 600, "end")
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
label(34, 464, "Positive values favor background packing. The intervals cross zero at 2K and 8K.", 19, sub)
save("packing")
