# -*- coding: utf-8 -*-
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
tok = None
names = []
for i in range(6):
    r = api.dataset_list_files('cosmorin/qcc-31-67947-frontier-set', page_token=tok) if tok else api.dataset_list_files('cosmorin/qcc-31-67947-frontier-set')
    for f in r.files:
        names.append((f.name, f.total_bytes))
    tok = getattr(r, 'next_page_token', None)
    print('page', i, len(r.files), 'token?', bool(tok))
    if not tok:
        break
for n, b in names:
    if 'invsqrt' in n or ('dqi' in n) or 'submission.npz' in n or n.endswith('README.md'):
        print(n, b)
print('total files', len(names))
