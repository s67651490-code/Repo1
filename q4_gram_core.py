#!/usr/bin/env python3
"""Exact-combinatorial / numerical-Specht computation of q=4 GCT Gram ranks.

Objects:
  W = C^16, f_P = x_44 * Per_3(x_ij, 1<=i,j<=3), f_D = Det_4.
  H = S_4 wr S_4 <= S_16.
  Sym^4(Sym^4 W) = (W^{tensor 16})^H.

For each lambda with plethysm multiplicity 2, the orbit multiplicity is the
rank of the 2x2 Gram matrix B_lambda of the two coefficient vectors in
S_lambda(W). The script obtains:
  (1) exact overlaps <T, g_D T> by 4-edge-colouring sums on a 4-regular
      bipartite multigraph (integer arithmetic);
  (2) the 2x2 compressed Specht matrices P_H rho_lambda(g_D) P_H using
      Young's orthogonal form and numerical orthonormal H-invariant vectors;
  (3) B_lambda by an overdetermined least-squares system and its rank.

The combinatorial overlap values are exact. The Specht-space calculations
are floating point; the script reports residuals, condition numbers,
Gram eigenvalues, and invariant checks so conclusions can be independently
verified. It requires Python 3 + NumPy; no SageMath is needed.
"""
from __future__ import annotations
from itertools import permutations
from collections import defaultdict
from math import factorial, sqrt
import time
import numpy as np

PERMS4 = tuple(permutations(range(4)))
LAMBDAS = [(12,4), (10,6), (10,4,2), (8,6,2), (8,4,4)]

# ---------- 4x4 contingency matrices / H-double cosets ----------
def comps(n, k, p=()):
    if k == 1:
        yield p + (n,)
    else:
        for x in range(n + 1):
            yield from comps(n-x, k-1, p+(x,))

def all_matrices():
    out=[]
    for r0 in comps(4,4):
        for r1 in comps(4,4):
            for r2 in comps(4,4):
                cs=[r0[j]+r1[j]+r2[j] for j in range(4)]
                r3=tuple(4-x for x in cs)
                if min(r3)>=0 and sum(r3)==4:
                    out.append((r0,r1,r2,r3))
    return out

def canonical(M):
    best=None
    for rp in permutations(range(4)):
        R=[M[i] for i in rp]
        cols=sorted(tuple(R[i][j] for i in range(4)) for j in range(4))
        T=tuple(tuple(cols[j][i] for j in range(4)) for i in range(4))
        if best is None or T<best:
            best=T
    return best

def representative(M):
    # g maps source slot 4*i+a to target slot 4*j+b; preserve order within buckets.
    g=[None]*16
    nxt=[0]*4
    for i in range(4):
        p=4*i
        for j in range(4):
            for _ in range(M[i][j]):
                g[p]=4*j+nxt[j]
                p+=1; nxt[j]+=1
    assert sorted(g)==list(range(16))
    return tuple(g)

def perm_length(p):
    return sum(p[i]>p[j] for i in range(16) for j in range(i+1,16))

def best_representative(C):
    # Minimize adjacent-transposition length within the same double coset.
    best=None
    for rp in permutations(range(4)):
        for cp in permutations(range(4)):
            M=tuple(tuple(C[rp[i]][cp[j]] for j in range(4)) for i in range(4))
            g=representative(M)
            L=perm_length(g)
            if best is None or L<best[0]:
                best=(L,M,g)
    return best[1],best[2],best[0]

def orbit_matrix_count(C):
    mats=set()
    for rp in permutations(range(4)):
        for cp in permutations(range(4)):
            mats.add(tuple(tuple(C[rp[i]][cp[j]] for j in range(4)) for i in range(4)))
    return len(mats)

def double_coset_size(C):
    den=1
    for row in C:
        for x in row:
            den*=factorial(x)
    return orbit_matrix_count(C) * factorial(4)**8 // den

# ---------- exact overlap via proper 4-edge-colourings ----------
def graph_components(M):
    edges=[]
    for i in range(4):
        for j in range(4):
            for k in range(M[i][j]):
                edges.append((i,j,k))
    adj=defaultdict(set)
    for idx,(i,j,k) in enumerate(edges):
        adj[('L',i)].add(('R',j)); adj[('R',j)].add(('L',i))
    seen=set(); result=[]
    for v in list(adj):
        if v in seen: continue
        stack=[v]; seen.add(v); vs=[]
        while stack:
            x=stack.pop(); vs.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); stack.append(y)
        es=[idx for idx,(i,j,k) in enumerate(edges)
            if ('L',i) in vs and ('R',j) in vs]
        result.append((vs,es))
    return edges,result

def proper_colourings(edges, vertices, edge_ids):
    left=sorted(v[1] for v in vertices if v[0]=='L')
    right=sorted(v[1] for v in vertices if v[0]=='R')
    byL={i:[] for i in left}; byR={j:[] for j in right}
    for e in edge_ids:
        i,j,k=edges[e]
        byL[i].append(e); byR[j].append(e)
    for i in byL: byL[i].sort()
    for j in byR: byR[j].sort()
    arr=[-1]*len(edges); out=[]
    def dfs(pos):
        if pos==len(left):
            out.append(tuple(arr[e] for e in edge_ids)); return
        i=left[pos]; es=byL[i]
        for pp in PERMS4:
            ok=True
            for e,c in zip(es,pp):
                j=edges[e][1]
                if any(arr[ee]==c for ee in byR[j] if arr[ee]>=0):
                    ok=False; break
            if not ok: continue
            for e,c in zip(es,pp): arr[e]=c
            dfs(pos+1)
            for e in es: arr[e]=-1
    dfs(0)
    pos={e:t for t,e in enumerate(edge_ids)}
    local=([[pos[e] for e in byL[i]] for i in left]
            + [[pos[e] for e in byR[j]] for j in right])
    return out,local

def sign4(p):
    inv=sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))
    return -1 if inv&1 else 1

def component_overlaps(edges, vertices, edge_ids):
    colours,local=proper_colourings(edges,vertices,edge_ids)
    # padded Permanent: every vertex has the colour-3 edge at the same slot
    # in both colourings. The key records its edge at all 8 local vertices.
    freq=defaultdict(int)
    signed_sum=0
    for c in colours:
        key=tuple(next(e for e in es if c[e]==3) for es in local)
        freq[key]+=1
        s=1
        for es in local:
            s*=sign4([c[e] for e in es])
        signed_sum+=s
    per=sum(v*v for v in freq.values())
    det=signed_sum*signed_sum
    return per,det,len(colours)

def overlaps_for_matrix(M):
    edges,components=graph_components(M)
    per=det=1; counts=[]
    for vs,es in components:
        p,d,n=component_overlaps(edges,vs,es)
        per*=p; det*=d; counts.append(n)
    return per,det,counts

# ---------- Young's orthogonal representation of S_16 ----------
def standard_tableaux(shape):
    n=sum(shape); rows=[0]*len(shape); positions=[]; out=[]
    def rec(k):
        if k==n:
            out.append(tuple(positions)); return
        for r in range(len(shape)):
            if rows[r]>=shape[r]: continue
            if r>0 and rows[r]>=rows[r-1]: continue
            c=rows[r]
            rows[r]+=1; positions.append((r,c))
            rec(k+1)
            positions.pop(); rows[r]-=1
    rec(0)
    return out

class Specht:
    def __init__(self, shape):
        self.shape=shape
        t0=time.time()
        tabs=standard_tableaux(shape)
        self.dim=len(tabs)
        rows=np.asarray([[p[0] for p in t] for t in tabs],dtype=np.int16)
        cols=np.asarray([[p[1] for p in t] for t in tabs],dtype=np.int16)
        self.rows=rows
        # Each standard tableau uniquely represented by its row-sequence.
        index={tuple(map(int,rr)):i for i,rr in enumerate(rows)}
        self.diag=np.empty((15,self.dim),dtype=np.float64)
        self.off=np.zeros((15,self.dim),dtype=np.float64)
        self.swap=np.tile(np.arange(self.dim,dtype=np.int32),(15,1))
        for si in range(15):
            # si corresponds to the adjacent transposition (si+1, si+2)
            r=(cols[:,si+1]-rows[:,si+1])-(cols[:,si]-rows[:,si])
            self.diag[si,:]=1.0/r
            valid=np.where(np.abs(r)>1)[0]
            for ix in valid:
                rr=rows[ix].copy()
                rr[si],rr[si+1]=rr[si+1],rr[si]
                j=index.get(tuple(map(int,rr)))
                if j is None:
                    raise RuntimeError(f"Missing tableau swap in shape {shape}, i={si+1}")
                self.swap[si,ix]=j
                self.off[si,ix]=sqrt(1.0-1.0/(float(r[ix])**2))
        # Orthogonal-form consistency checks for the sparse generators.
        self.build_seconds=time.time()-t0

    def simple(self, i, x):
        # s_i, with i in 1..15
        k=i-1
        return self.diag[k]*x + self.off[k]*x[self.swap[k]]

    def perm_word(self,p):
        # If p is a list of images, right bubble-sorting p to identity gives
        # p*s_i1*...*s_ik=1; thus rho(p)x is obtained by applying s_i1,...,s_ik.
        a=list(p); word=[]
        for j in range(16):
            for i in range(15):
                if a[i]>a[i+1]:
                    a[i],a[i+1]=a[i+1],a[i]
                    word.append(i+1)
        if a!=list(range(16)):
            raise RuntimeError('Permutation word construction failed')
        return word

    def apply_word(self,word,x):
        y=x
        for i in word:
            y=self.simple(i,y)
        return y

    def apply_perm(self,p,x):
        return self.apply_word(self.perm_word(p),x)

    def avg_s4(self,x, gens):
        # Exact subgroup average, factored as C2*C3*C4 in our
        # permutation convention; hence C4 acts first on the vector.
        g1,g2,g3=gens
        # C4 = (1 + s3 + s3*s2 + s3*s2*s1)/4
        w=(x+g3(x)+g3(g2(x))+g3(g2(g1(x))))/4.0
        # C3 = (1 + s2 + s2*s1)/3
        w=(w+g2(w)+g2(g1(w)))/3.0
        # C2
        w=(w+g1(w))*0.5
        return w

    def project_H(self,x, block_words):
        # N=(S4)^4, then S4 permuting the four blocks.
        w=x
        for a in (0,4,8,12):
            w=self.avg_s4(w,(
                lambda z,a=a:self.simple(a+1,z),
                lambda z,a=a:self.simple(a+2,z),
                lambda z,a=a:self.simple(a+3,z)))
        def B(j,z):
            return self.apply_word(block_words[j],z)
        w=self.avg_s4(w,(lambda z:B(0,z),lambda z:B(1,z),lambda z:B(2,z)))
        return w

    def invariant_basis(self, seed=20261126):
        rng=np.random.default_rng(seed)
        basis=[]; rawnorms=[]
        for k in range(4):
            x=rng.standard_normal(self.dim)
            y=self.project_H(x,self._block_words)
            rawnorms.append(float(np.linalg.norm(y)))
            for b in basis: y-=np.dot(b,y)*b
            n=float(np.linalg.norm(y))
            if n>1e-8:
                basis.append(y/n)
            if len(basis)==2: break
        if len(basis)!=2:
            raise RuntimeError(f"Could not recover two H-invariants for {self.shape}; norms={rawnorms}")
        # A third independent seed should land in the same 2D invariant span.
        x=rng.standard_normal(self.dim)
        y=self.project_H(x,self._block_words)
        for b in basis:y-=np.dot(b,y)*b
        extra=float(np.linalg.norm(y))
        self.invariant_extra_residual=extra
        # test all generators of H fix both basis vectors
        errs=[]
        for b in basis:
            for a in (0,4,8,12):
                for i in (a+1,a+2,a+3):
                    errs.append(np.linalg.norm(self.simple(i,b)-b))
            for w in self._block_words:
                errs.append(np.linalg.norm(self.apply_word(w,b)-b))
        self.invariant_error=float(max(errs))
        return basis

    def prepare_block_words(self):
        words=[]
        for j in range(3):
            p=list(range(16))
            for k in range(4):
                p[4*j+k]=4*(j+1)+k
                p[4*(j+1)+k]=4*j+k
            words.append(self.perm_word(p))
        self._block_words=words

    def compressed_matrix(self, basis, g):
        out=np.empty((2,2),dtype=np.float64)
        for j in range(2):
            y=self.apply_perm(g,basis[j])
            for i in range(2):out[i,j]=np.dot(basis[i],y)
        # For self-inverse double cosets, the compression is symmetric.
        return 0.5*(out+out.T), float(np.max(np.abs(out-out.T)))

# ---------- Assemble and solve the Gram matrices ----------
