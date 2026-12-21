# -*- coding: utf-8 -*-
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
tok = None
top = {}
for i in range(20):
    if tok:
        r = api.dataset_list_files('cosmorin/qcc-pinned-archives-members', page_token=tok)
    else:
        r = api.dataset_list_files('cosmorin/qcc-pinned-archives-members')
    for f in r.files:
        parts = f.name.split('/')
        t = parts[0] if len(parts) > 1 else '(root)'
        top.setdefault(t, [0, 0])
        top[t][0] += 1
        top[t][1] += f.total_bytes
    tok = getattr(r, 'next_page_token', None)
    if not tok:
        break
for k, (n, b) in sorted(top.items(), key=lambda kv: -kv[1][1])[:40]:
    print(k, n, round(b / 1e6, 1), 'MB')
