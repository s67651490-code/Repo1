#!/usr/bin/env python3
"""Prepare one minimal permutation representative for each S4 wr S4 double coset."""
import importlib.util
from pathlib import Path
BASE=Path(__file__).resolve().parent
p=BASE/'q4_gram_core.py'
spec=importlib.util.spec_from_file_location('q4core',p)
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
classes=sorted({q.canonical(M) for M in q.all_matrices()})
assert len(classes)==43
with open(BASE/'q4_double_coset_reps.txt','w') as f:
    for ix,C in enumerate(classes):
        M,g,L=q.best_representative(C)
        f.write(str(ix)+' '+' '.join(map(str,g))+'\n')
print('Prepared',len(classes),'double-coset representatives.')
