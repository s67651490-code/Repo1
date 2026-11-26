#!/usr/bin/env python3
"""Joint reconstruction of the five q=4 two-dimensional Gram blocks."""
import pickle, time, csv
from pathlib import Path
BASE=Path(__file__).resolve().parent
import numpy as np
import importlib.util

with open(BASE/'q4_gram_data.pkl','rb') as f:data=pickle.load(f)
p=BASE/'q4_gram_core.py'
spec=importlib.util.spec_from_file_location('q4core',p)
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)

classes=data['classes']; reps=data['reps']; sizes=data['sizes']
sp=data['sp']; sd=data['sd']; csums=data['csums']; lams=data['lams']; mult=data['lam_mult']
bP=data['bP']; bD=data['bD']
candidate_order=[(12,4),(10,6),(10,4,2),(8,6,2),(8,4,4)]
simple_order=[lam for lam in lams if mult[lam]==1]

A_by_lam={}; start=time.time()
for lam in candidate_order:
    t=time.time(); S=g.Specht(lam);S.prepare_block_words()
    basis=S.invariant_basis(seed=20261126+sum(lam))
    mats=[]; asym=[]
    for rep in reps:
        a,e=S.compressed_matrix(basis,rep)
        mats.append(a);asym.append(e)
    A_by_lam[lam]=mats
    trace_error=max(abs(np.trace(mats[i])-float(csums[lam][i]/sizes[i])) for i in range(43))
    print('lambda',lam,'Specht dim',S.dim,
          'H-invariant error',f'{S.invariant_error:.2e}',
          '2D-span residual',f'{S.invariant_extra_residual:.2e}',
          'character-trace check',f'{trace_error:.3e}',
          'time',round(time.time()-t,2),flush=True)

# Each equation has 15 unknown entries (three real-symmetric entries per lambda).
C=[]
for i in range(43):
    row=[]
    for lam in candidate_order:
        a=A_by_lam[lam][i]
        a=0.5*(a+a.T)
        row.extend([a[0,0],a[1,1],2*a[0,1]])
    C.append(row)
C=np.asarray(C,dtype=float)
rankC=np.linalg.matrix_rank(C,tol=1e-9)
condC=np.linalg.cond(C)
print('joint system:',C.shape,'rank',rankC,'condition',f'{condC:.3e}')
if rankC!=15:raise RuntimeError('Gram reconstruction system is not full column rank')

solutions={}
for label,svals,bnorm in [('padded_Per',sp,bP),('Det4',sd,bD)]:
    # Subtract all 23 multiplicity-one components, whose Gram blocks are scalars.
    scalar=np.zeros(43,dtype=float)
    for lam in simple_order:
        for i in range(43):
            scalar[i]+=float(bnorm[lam])*float(csums[lam][i]/sizes[i])
    y=np.asarray([float(v) for v in svals])-scalar
    sol,resid,rank,sing=np.linalg.lstsq(C,y,rcond=None)
    pred=C@sol
    maxres=float(np.max(np.abs(pred-y)))
    relres=float(np.linalg.norm(pred-y)/np.linalg.norm(y))
    print('\n'+label,'rank',rank,'max residual',f'{maxres:.3e}',
          'relative residual',f'{relres:.3e}')
    if rank!=15 or maxres>1e-8:raise RuntimeError('Gram solve did not pass residual/rank checks')
    solutions[label]={}
    print('lambda | rank | minimum eigenvalue | maximum eigenvalue | trace (exact)')
    for j,lam in enumerate(candidate_order):
        x=sol[3*j:3*j+3]
        B=np.array([[x[0],x[2]],[x[2],x[1]]])
        eig=np.linalg.eigvalsh(B)
        tr_exact=float(bnorm[lam])
        if eig[0]<=1e-8:raise RuntimeError(f'Gram block not positive definite: {label} {lam} {eig}')
        if abs(np.trace(B)-tr_exact)>1e-8:raise RuntimeError(f'Trace mismatch: {label} {lam}')
        solutions[label][lam]={'B':B,'eigenvalues':eig,'trace_exact':bnorm[lam]}
        print(lam,'| 2 |',f'{eig[0]:.12f}','|',f'{eig[1]:.12f}','|',bnorm[lam])
    solutions[label]['max_residual']=maxres
    solutions[label]['relative_residual']=relres

with open(BASE/'q4_gram_final_results.pkl','wb') as f:
    pickle.dump({'solutions':solutions,'system_rank':rankC,'system_condition':condC,
                 'candidate_order':candidate_order},f)
with open(BASE/'q4_gram_ranks_summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['lambda','gamma_Per','gamma_Det','min_eig_Per','min_eig_Det','trace_Per_exact','trace_Det_exact'])
    for lam in candidate_order:
        bp=solutions['padded_Per'][lam];bd=solutions['Det4'][lam]
        w.writerow([str(lam),2,2,format(bp['eigenvalues'][0],'.12g'),format(bd['eigenvalues'][0],'.12g'),
                    str(bp['trace_exact']),str(bd['trace_exact'])])
print('\nSaved q4_gram_final_results.pkl and q4_gram_ranks_summary.csv')
print('Total solve seconds',round(time.time()-start,2))
