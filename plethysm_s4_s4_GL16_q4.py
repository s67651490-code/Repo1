from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from math import factorial, comb

def parts(n,maxp=None,maxlen=None):
 if n==0: yield (); return
 if maxp is None or maxp>n:maxp=n
 if maxlen is not None and maxlen<=0:return
 for a in range(maxp,0,-1):
  for r in parts(n-a,a,None if maxlen is None else maxlen-1):yield(a,)+r

def z(mu):
 c=Counter(mu);v=1
 for a,k in c.items():v*=a**k*factorial(k)
 return v

def mul(A,B):
 C=defaultdict(Fraction)
 for a,x in A.items():
  for b,y in B.items():C[tuple(sorted(a+b,reverse=True))]+=x*y
 return {k:v for k,v in C.items() if v}
def scale(A,s):return {k:v*s for k,v in A.items() if v*s}
def add(A,B):
 C=A.copy()
 for k,v in B.items():C[k]=C.get(k,Fraction(0))+v
 return {k:v for k,v in C.items() if v}
def adams(A,k):return {tuple(k*x for x in p):v for p,v in A.items()}
def skew(lam,nu):return {(i,j) for i,row in enumerate(lam) for j in range(nu[i] if i<len(nu) else 0,row)}
def border(c):
 if not c:return False
 seen={next(iter(c))};st=list(seen)
 while st:
  i,j=st.pop()
  for x in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):
   if x in c and x not in seen:seen.add(x);st.append(x)
 if len(seen)!=len(c):return False
 return not any({(i,j),(i+1,j),(i,j+1),(i+1,j+1)}<=c for i,j in c)
@lru_cache(None)
def chi(lam,mu):
 if sum(lam)!=sum(mu):return 0
 if not mu:return int(not lam)
 k=mu[0];s=0
 for nu in parts(sum(lam)-k,lam[0] if lam else 0,len(lam)):
  if any(nu[i]>(lam[i] if i<len(lam) else 0) for i in range(len(nu))):continue
  c=skew(lam,nu)
  if len(c)==k and border(c):s+=(-1)**(len({i for i,j in c})-1)*chi(nu,mu[1:])
 return s

s4={mu:Fraction(1,z(mu)) for mu in parts(4)}
psi2=adams(s4,2); psi3=adams(s4,3); psi4=adams(s4,4)
# h4[s4] formula, s_4 = h_4
ps={}
ps=add(ps,scale(mul(mul(s4,s4),mul(s4,s4)),Fraction(1,24)))
ps=add(ps,scale(mul(mul(s4,s4),psi2),Fraction(6,24)))
ps=add(ps,scale(mul(psi2,psi2),Fraction(3,24)))
ps=add(ps,scale(mul(s4,psi3),Fraction(8,24)))
ps=add(ps,scale(psi4,Fraction(6,24)))
co={}
for lam in parts(16):
 a=sum(c*chi(lam,mu) for mu,c in ps.items())
 if a:co[lam]=a
def weyl_dimension(lam, n=16):
    p = list(lam) + [0] * (n - len(lam))
    value = Fraction(1)
    for i in range(n):
        for j in range(i + 1, n):
            value *= Fraction(p[i] - p[j] + j - i, j - i)
    assert value.denominator == 1
    return int(value)

ambient_dim = comb(comb(16 + 4 - 1, 4) + 4 - 1, 4)
decomp_dim = sum(int(mult) * weyl_dimension(lam) for lam, mult in co.items())
assert decomp_dim == ambient_dim
print("Plethysm: Sym^4(Sym^4(C^16))")
print("Nonzero Schur constituents:", len(co))
print("Multiplicity histogram:", dict(sorted(Counter(co.values()).items())))
print("Maximum multiplicity:", int(max(co.values())))
print("Dimension check:", decomp_dim, "=", ambient_dim, "[PASS]")
print("\nFull decomposition (partition: multiplicity):")
for lam in sorted(co, key=lambda p: (-p[0], len(p), p)):
    print(f"  {lam}: {int(co[lam])}")
print("\nMultiplicity-two candidates:")
for lam, mult in sorted(co.items(), key=lambda kv: (-kv[0][0], len(kv[0]), kv[0])):
    if mult > 1:
        print(f"  {lam}: {int(mult)}")
