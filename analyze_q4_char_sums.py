import importlib.util
from pathlib import Path
import csv
BASE=Path(__file__).resolve().parent
from collections import Counter,defaultdict
from fractions import Fraction
from math import factorial

p=BASE/'q4_gram_core.py'
spec=importlib.util.spec_from_file_location('gct',p);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
# load MN routines from q4 ambient script
p2=BASE/'plethysm_s4_s4_GL16_q4.py';sp2=importlib.util.spec_from_file_location('pleth',p2);pl=importlib.util.module_from_spec(sp2);sp2.loader.exec_module(pl)
classes=sorted({g.canonical(M) for M in g.all_matrices()})
H=factorial(4)**5; G=factorial(16)
# exact overlap values and sizes
sizes=[]; ovp=[]; ovd=[]; mats=[]; reps=[]
for ix,C in enumerate(classes):
 M,rep,L=g.best_representative(C)
 pval,dval,counts=g.overlaps_for_matrix(M)
 mats.append(M);reps.append(rep);sizes.append(g.double_coset_size(C));ovp.append(pval);ovd.append(dval)
assert sum(sizes)==G
pnorm=ovp[0];dnorm=ovd[0]
assert pnorm==144**4 and dnorm==576**4
sp= [Fraction(x,pnorm) for x in ovp]
sd= [Fraction(x,dnorm) for x in ovd]
# cycle histograms from C++
hist=[defaultdict(int) for _ in range(43)]
with open(BASE/'q4_character_hist.txt') as f:
 for line in f:
  ix,key,count=map(int,line.split())
  if key==0:mu=(16,)
  else:
   a=[]
   while key:
    q=key&15
    if q==0:break
    a.append(q);key>>=4
   mu=tuple(a)
  hist[ix][mu]+=count
assert all(sum(h.values())==H for h in hist)
# q4 constituents (from exact plethysm output)
lams=list(pl.co.keys())
# explicitly sort by same list as output for ease
lam_mult={lam:int(mult) for lam,mult in pl.co.items()}
csums={}
for lam in lams:
 vals=[]
 for ix in range(43):
  sh=sum(cnt*pl.chi(lam,mu) for mu,cnt in hist[ix].items())
  c=Fraction(sizes[ix],H)*sh
  assert c.denominator==1, (lam,ix,c)
  vals.append(int(c))
 csums[lam]=vals
# verify identity central character sums recover plethysm multiplicities
for lam,mult in lam_mult.items():
 assert csums[lam][0]==H*mult,(lam,csums[lam][0],H*mult)
# normalized central projection norms
bP={};bD={}
for lam in lams:
 dlam=pl.chi(lam,(1,)*16)
 bP[lam]=Fraction(dlam,G)*sum(csums[lam][i]*sp[i] for i in range(43))
 bD[lam]=Fraction(dlam,G)*sum(csums[lam][i]*sd[i] for i in range(43))
print('H=',H,'G=',G,'doublecosets=',len(classes))
print('check all 28 multiplicities: PASS')
print('central projection norms (normalized by total tensor norm):')
for lam in lams:
 print(lam,'m=',lam_mult[lam],'Per=',float(bP[lam]),'Det=',float(bD[lam]))
print('sums',sum(bP.values()),sum(bD.values()))
# save serializable data for main numerical solve
import pickle
with open(BASE/'q4_gram_data.pkl','wb') as f:
 pickle.dump({'classes':classes,'mats':mats,'reps':reps,'sizes':sizes,
              'sp':sp,'sd':sd,'csums':csums,'lams':lams,'lam_mult':lam_mult,
              'bP':bP,'bD':bD},f)

with open(BASE/'q4_all_constituents.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['lambda','ambient_plethysm_multiplicity','gamma_padded_Per','gamma_Det4','normalized_projection_norm_Per_exact','normalized_projection_norm_Det_exact'])
 for lam in lams:
  m=lam_mult[lam]
  w.writerow([str(lam),m,m,m,str(bP[lam]),str(bD[lam])])
with open(BASE/'q4_double_coset_overlap_data.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['double_coset_index','double_coset_size','overlap_Per_exact','overlap_Det_exact','overlap_Per_normalized_exact','overlap_Det_normalized_exact'])
 for i in range(43):
  w.writerow([i,sizes[i],ovp[i],ovd[i],str(sp[i]),str(sd[i])])
