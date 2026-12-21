# -*- coding: utf-8 -*-
"""Check markdown table column consistency (escape-aware) in the article."""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "docs/wechat_article.md"
lines = open(path, encoding="utf-8").read().splitlines()

in_code = False
tables, cur = [], []
cur_line = 0


def split_row(line: str):
    raw = line.strip()
    if raw.startswith("|"):
        raw = raw[1:]
    if raw.endswith("|") and not raw.endswith("\\|"):
        raw = raw[:-1]
    cells, cur_c, i = [], "", 0
    while i < len(raw):
        if raw[i] == "\\" and i + 1 < len(raw) and raw[i + 1] in "|\\":
            cur_c += raw[i + 1]
            i += 2
            continue
        if raw[i] == "|":
            cells.append(cur_c)
            cur_c = ""
            i += 1
            continue
        cur_c += raw[i]
        i += 1
    cells.append(cur_c)
    return cells


for n, ln in enumerate(lines, 1):
    if ln.startswith("```"):
        in_code = not in_code
        continue
    if in_code:
        continue
    if ln.startswith("|"):
        cells = split_row(ln)
        if not cur:
            cur_line = n
        cur.append((n, len(cells), cells))
    else:
        if cur:
            tables.append((cur_line, cur))
            cur = []
if cur:
    tables.append((cur_line, cur))

bad = 0
for start, rows in tables:
    widths = {w for _, w, _ in rows}
    status = "OK" if len(widths) == 1 else "MISMATCH " + str(sorted(widths))
    if len(widths) != 1:
        bad += 1
        for n, w, cells in rows:
            if w != max(widths):
                print(f"  line {n}: {w} cols -> {cells}")
    print(f"table @line {start}: {status} (rows={len(rows)}, cols={max(widths)})")
print(f"consistent: {len(tables) - bad}/{len(tables)}")
