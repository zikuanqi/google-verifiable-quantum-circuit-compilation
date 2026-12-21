# -*- coding: utf-8 -*-
"""Find lines with unbalanced ** or ` markers (which break simple inline rendering)."""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "docs/wechat_article.md"
lines = open(path, encoding="utf-8").read().splitlines()
in_code = False
found = 0
for n, ln in enumerate(lines, 1):
    if ln.startswith("```"):
        in_code = not in_code
        continue
    if in_code:
        continue
    if ln.count("**") % 2 == 1:
        print(f"{n} [bold] {ln[:110]}")
        found += 1
    # inline code: count single backticks not part of fences
    if ln.count("`") % 2 == 1:
        print(f"{n} [code] {ln[:110]}")
        found += 1
print("issues:", found)
