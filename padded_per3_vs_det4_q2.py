from itertools import permutations, product
from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
from math import factorial

N_POS=8
K_BLOCK=4
K_ORDER=factorial(4)**2*factorial(2)

# partitions of n
def parts(n, maxpart=None, maxlen=None):
    if n==0:
        yield (); return
    if maxpart is None or maxpart>n: maxpart=n
    if maxlen is not None and maxlen<=0: return
    for a in range(maxpart,0,-1):
        ml=None if maxlen is None else maxlen-1
        for rest in parts(n-a,a,ml): yield (a,)+rest

def skew_cells(lam,nu):
    return {(i,j) for i,row in enumerate(lam) for j in range(nu[i] if i<len(nu) else 0,row)}

def is_border(cells):
    if not cells:return False
    seen={next(iter(cells))}; stack=list(seen)
    while stack:
        i,j=stack.pop()
        for p in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):
            if p in cells and p not in seen: seen.add(p); stack.append(p)
    if len(seen)!=len(cells):return False
    return not any({(i,j),(i+1,j),(i,j+1),(i+1,j+1)}<=cells for i,j in cells)

@lru_cache(None)
def chi(lam,mu):
    if sum(lam)!=sum(mu):return 0
    if not mu:return int(not lam)
    k=mu[0]; out=0
    for nu in parts(sum(lam)-k, lam[0] if lam else 0, len(lam)):
        if any(nu[i]>(lam[i] if i<len(lam) else 0) for i in range(len(nu))):continue
        cells=skew_cells(lam,nu)
        if len(cells)==k and is_border(cells):
            h=len({i for i,j in cells})
            out+=(-1)**(h-1)*chi(nu,mu[1:])
    return out

def cycle_type(p):
    seen=[False]*len(p); out=[]
    for i in range(len(p)):
        if not seen[i]:
            j=i; l=0
            while not seen[j]: seen[j]=True; l+=1; j=p[j]
            out.append(l)
    return tuple(sorted(out, reverse=True))

def compose(p,q): return tuple(p[q[i]] for i in range(len(p)))

def wreath_K():
    out=[]
    p4=list(permutations(range(4)))
    # two local perms, and block permutation
    for bp in permutations(range(2)):
        for locs in product(p4, repeat=2):
            p=[None]*8
            for b in range(2):
                for i in range(4):p[4*b+i]=4*bp[b]+locs[b][i]
            out.append(tuple(p))
    assert len(out)==K_ORDER
    return out

def rep_from_matrix(M):
    # M_ij = count from source block i sent to target block j
    q_blocks=[[] for _ in range(2)]
    for i in range(2):
        src=list(range(4*i,4*i+4)); c=0
        for j in range(2):
            for _ in range(M[i][j]): q_blocks[j].append(src[c]); c+=1
        assert c==4
    g=[None]*8
    for j in range(2):
        s=sorted(q_blocks[j]); assert len(s)==4
        for k,x in enumerate(s):g[x]=4*j+k
    assert sorted(g)==list(range(8))
    return tuple(g)

# degree 4 polarized symmetric tensor coefficient dictionary, raw coeff +/-1 per ordered tuple
def tensor_perm3_padded():
    # per3 terms: choose permutation columns for rows 0,1,2; then x_44
    terms=[]
    for p in permutations(range(3)):
        cells=[3*i+p[i] for i in range(3)] + [15] # x_44 index 3*4+3=15
        terms.append((tuple(cells),1))
    d={}
    for cells,c in terms:
        for q in permutations(cells):
            d[q]=c
    assert len(d)==6*24
    return d

def sign(p):
    inv=sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))
    return -1 if inv%2 else 1

def tensor_det4():
    terms=[]
    for p in permutations(range(4)):
        cells=[4*i+p[i] for i in range(4)]
        terms.append((tuple(cells),sign(p)))
    d={}
    for cells,c in terms:
        for q in permutations(cells):d[q]=c
    assert len(d)==24*24
    return d

def tensor_square(t):
    out={}
    for a,ca in t.items():
        for b,cb in t.items():out[a+b]=ca*cb
    return out

def overlap(t2, g):
    # <t, g.t>; action on positions; compute sum_i c_i c_{g^{-1} i}
    inv=[None]*8
    for i,j in enumerate(g):inv[j]=i
    total=0
    for tup,c in t2.items():
        moved=tuple(tup[inv[j]] for j in range(8))
        total += c*t2.get(moved,0)
    return total

# Three double coset reps and sizes
matrices=[((4,0),(0,4)),((3,1),(1,3)),((2,2),(2,2))]
# sizes from matrix orbit sizes * (4!)^4 / product factorial entries
sizes=[1152,18432,20736]

K=wreath_K()
reps=[rep_from_matrix(M) for M in matrices]

# compute character sums over each double coset via |D|/|K| * sum_{k in K} chi(gk)
cycle_counts=[]
for g in reps:
    cc=Counter(cycle_type(compose(g,k)) for k in K)
    cycle_counts.append(cc)

print('K order',len(K),'double coset sizes',sizes,'sum',sum(sizes),'8!',factorial(8))

# expected lambda partitions from invariant calculation
lams=[]
for lam in parts(8):
    inv=Fraction(sum(cnt*chi(lam,ct) for ct,cnt in Counter(cycle_type(k) for k in K).items()),K_ORDER)
    if inv:
        lams.append((lam,inv))
print('K-invariant multiplicities',lams)

for kind,t in [('padded_per3_x44',tensor_perm3_padded()),('det4',tensor_det4())]:
    t2=tensor_square(t)
    norm=sum(Fraction(c*c,1) for c in t2.values())
    print('\n',kind,'deg4 tensor support',len(t),'deg8 support',len(t2),'raw_norm_sq',norm)
    # squared projection / norm total = d_lambda/8! sum_{double cosets} sum_D chi(sigma)*overlap(sigma)/norm
    # overlap raw integer; divide by norm
    total=Fraction(0)
    for lam, mult in lams:
        dim=chi(lam,(1,)*8)
        weighted=Fraction(0)
        for size,cc,g in zip(sizes,cycle_counts,reps):
            chsum=sum(cnt*chi(lam,ct) for ct,cnt in cc.items())
            dsum=Fraction(size,K_ORDER)*chsum
            ov=overlap(t2,g)
            weighted += dsum*Fraction(ov, norm)
        proj=Fraction(dim,factorial(8))*weighted
        total+=proj
        print(lam,'a=',mult,'dim=',dim,'projection_norm=',proj,'occ=',proj>0)
    print('sum projections',total)
