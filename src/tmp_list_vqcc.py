# -*- coding: utf-8 -*-
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
tok = None
names = []
for i in range(20):
    if tok:
        r = api.dataset_list_files('prvsiyan/vqcc-frontier-components', page_token=tok)
    else:
        r = api.dataset_list_files('prvsiyan/vqcc-frontier-components')
    for f in r.files:
        names.append((f.name, f.total_bytes))
    tok = getattr(r, 'next_page_token', None)
    if not tok:
        break
print('total', len(names))
top = {}
for n, b in names:
    t = n.split('/')[0]
    top.setdefault(t, [0, 0])
    top[t][0] += 1
    top[t][1] += b
for k, (c, b) in sorted(top.items(), key=lambda kv: -kv[1][1])[:30]:
    print(k, c, round(b / 1e6, 1), 'MB')
for n, b in names:
    if n.startswith(('dqi_', 'chem_', 'invsqrt_')):
        print(n, b)
