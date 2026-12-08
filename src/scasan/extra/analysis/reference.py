"""Literal sparse SAN, with physical virtual edges and independent normalizers."""
from dataclasses import replace
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import roc_auc_score,average_precision_score

from scasan.graph import ActivityGraph
from scasan.extra.measurements.checks import reference_figure
from scasan.synthetic import toy_graphs
from scasan.extra.measurements.walks import represent,SAN,iterate
from scasan.extra.measurements.data import subset


def norm(matrix):
    m=matrix.tocsr().astype(float)
    sums=np.asarray(m.sum(axis=1)).ravel()
    return m.multiply(np.divide(1,sums,out=np.zeros_like(sums),where=sums!=0)[:,None]).tocsr()


class ExplicitSAN:
    def __init__(self,rep,seeds,virtual,weighted,k=0,n=1):
        g=rep.graph; self.n=g.n_users; a=g.n_activities
        self.seed=np.zeros(self.n); self.seed[seeds]=1/len(seeds)
        self.acts=np.flatnonzero(np.isin(g.creators,seeds))
        w=rep.ownership if weighted else np.ones(a)
        C=sparse.csr_matrix((w,(np.arange(a),g.creators)),shape=(a,self.n))
        M=g.mentions.copy(); F=g.follows.copy(); E=g.friendship.copy()
        if not weighted:
            for m in (M,F,E): m.data.fill(1)
        inactive=np.flatnonzero(np.asarray(C.sum(0)).ravel()==0)
        if virtual=="vua":
            rr=np.repeat(self.acts,len(inactive)); cc=np.tile(inactive,len(self.acts))
            C+=sparse.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=C.shape)
        if virtual=="vau":
            empty=np.flatnonzero(np.diff(M.indptr)==0)
            rr=np.repeat(empty,len(seeds)); cc=np.tile(seeds,len(empty))
            M+=sparse.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=C.shape)
        self.creator=norm(C.T); self.back=norm(C+M)
        self.loop=np.asarray(self.creator.sum(1)).ravel()==0
        degree=np.asarray(E.sum(1)).ravel()
        self.divisor=(degree+np.asarray(M.sum(0)).ravel()+
                      np.asarray((C>0).T @ np.asarray(F.sum(0)).ravel()).ravel())
        self.layer=np.r_[np.where(self.loop,1,.05*np.power(.9,np.log2(degree))),np.full(a,.5)]
        self.follow=norm(F); self.friend=norm(E)
        self.empty=np.diff(F.indptr)==0
        self.k=k; self.steps=n

    def initial(self):
        return np.r_[self.seed,np.zeros(len(self.empty))]

    def step(self,x):
        same=x*self.layer
        u,a=same[:self.n],same[self.n:]
        su=.85*(self.friend.T@u)+.15*self.seed*u.sum()
        for _ in range(self.steps):
            result=.85*(self.follow.T@a)
            result[self.acts]+=(a[self.empty].sum()+.15*a[~self.empty].sum())/len(self.acts)
            a=result
        cross=x*(1-self.layer); u,v=cross[:self.n],cross[self.n:]
        for _ in range(2*self.k+1):
            u,v=self.back.T@v+self.loop*u,self.creator.T@u
        return np.r_[u+su,v+a]


def random_graph(rng,n):
    a=n+7
    order=np.arange(n)
    friend=sparse.csr_matrix((np.ones(n),(order,np.roll(order,1))),shape=(n,n))
    friend=(friend+friend.T).tocsr()
    owner=rng.integers(n-3,size=a); kinds=rng.integers(2,size=a)
    def rel(rows,cols,shape): return sparse.csr_matrix((rng.integers(1,4,len(rows)),(rows,cols)),shape=shape)
    mr=rng.integers(a,size=n); fr=rng.choice(np.flatnonzero(kinds),n)
    return ActivityGraph(order,friend,owner,kinds,rel(mr,rng.integers(n,size=n),(a,n)),rel(fr,rng.integers(a,size=n),(a,a)),n//2)


def medium(raw,n,seed):
    rng=np.random.default_rng(seed)
    h=raw.n_honest
    nh=n*9//10
    ids=np.r_[np.sort(rng.choice(h,nh,False)),np.sort(rng.choice(np.arange(h,raw.n_users),n-nh,False))]
    return subset(raw,ids,repair=True,rng=rng)


def validate(st):
    rng=np.random.default_rng(st.cfg["seed"])
    raw,seeds,_,_=st.replay("D")
    rows=[]; toys=[]
    def compare(label,g,seeds,aggregated,weighted,mode,k,n,full=False):
        rep=represent(g,aggregated); op=SAN(rep,seeds,virtual=mode,weighted=weighted,k=k,activity_steps=n)
        ref=ExplicitSAN(rep,seeds,mode,weighted,k,n)
        size=len(op.initial()); dense=size<300
        err=0.; mass=0.; minimum=1.
        # Small fixtures check all rows of P. Large fixtures sample stratified rows.
        strata=[np.asarray(seeds),op.inactive,op.n+op.trusted,op.n+np.flatnonzero(rep.graph.kinds)]
        ids=(np.arange(size) if dense else np.unique(np.concatenate(
            [rng.choice(size,min(size,50),False)]+[x[:2] for x in strata])))
        # Batch small one-hot walks by sparse reference once; implicit algorithm remains independently evaluated.
        for i in range(len(ids)+5):
            x=np.zeros(size)
            if i<len(ids): x[ids[i]]=1
            else: x=rng.random(size); x/=x.sum()
            left=op.step(x); right=ref.step(x)
            err=max(err,float(abs(left-right).max()))
            mass=max(mass,abs(left.sum()-1),abs(right.sum()-1)); minimum=min(minimum,float(left.min()),float(right.min()))
        x,t=iterate(op,1e-10,st.cfg["max_iterations"],1); y,u=iterate(ref,1e-10,st.cfg["max_iterations"],1)
        s=x[:op.n]/op.divisor; q=y[:op.n]/ref.divisor
        valid=np.arange(op.n)>=g.n_honest
        ae=abs(roc_auc_score(valid,-s)-roc_auc_score(valid,-q))
        ap=abs(average_precision_score(valid,-s)-average_precision_score(valid,-q))
        assert err<1e-10 and mass<1e-10 and minimum>=-1e-14 and max(abs(s-q))<1e-10 and t[-1][1]<=1e-10 and u[-1][1]<=1e-10
        rows.append(dict(graph=label,aggregate=aggregated,weighted=weighted,virtual=mode,k=k,n=n,states=size,
                         singletons=len(ids),random_vectors=5,one_step_max_error=err,mass_error=mass,min_entry=minimum,
                         divisor_error=np.max(abs(op.divisor-ref.divisor)),score_max_error=max(abs(s-q)),
                         score_l1=np.sum(abs(s-q)),rank_spearman=spearmanr(s,q).statistic,
                         auc_delta_abs=ae,ap_delta_abs=ap,iterations=len(t),reference_iterations=len(u)))
        assert np.allclose(op.divisor,ref.divisor,rtol=0,atol=1e-12)
        if label in ("tdsc_fig2b","scasan_toy"):
            toys.append({**rows[-1],"auc_explicit":roc_auc_score(valid,-q),"auc_implicit":roc_auc_score(valid,-s)})
    for name,g in (("tdsc_fig2b",reference_figure()),("scasan_toy",toy_graphs()[1])):
        for agg in (False,True):
            for mode in ("none","vua","vau"):
                for k in range(6): compare(name,g,np.array([2]),agg,False,mode,k,1)
    for i in range(st.cfg["reference_random_graphs"]):
        g=random_graph(rng,10+4*i)
        for mode in ("none","vua","vau"):
            compare(f"random{i}",g,np.unique(g.creators)[:2],i%2==0,i%4 in (0,1),mode,i%3,1+i%2)
    for i,n in enumerate((1000,2000,5000)):
        g=medium(raw,n,31+i)
        for mode in ("none","vua","vau"):
            compare(f"medium{n}",g,np.unique(g.creators[g.creators<g.n_honest])[:3],i==1,i!=0,mode,1,2)
    for agg,w in ((False,False),(True,True)):
        for mode in ("none","vua","vau"): compare("facebook_D_pair0",raw,seeds,agg,w,mode,0,1)
    st.table("summary/baseline_reference_equivalence.csv",rows)
    st.table("summary/baseline_toy_validation.csv",toys)
    st.table("summary/baseline_score_direction.csv",[dict(trust_order="honest>sybil",auc=roc_auc_score([0,0,1,1],[-4,-3,-2,-1]),positive="sybil",score="-trust")])
    st.note("baseline_formula_audit.md","Zhang et al. (TDSC 2023), pp. 1217–1219 Algorithms 1–3 and pp. 1223–1224 Algorithms 4–5. ExplicitSAN builds physical creation/mention edges, uses separately normalized CSR blocks and applies seed redistribution at each follow step. VUA extends C in both directions, re-evaluates source coupling and counts augmented creator paths. VAU extends empty mention rows. Algorithm 1 counts two contributions for coincident creator/mention endpoints. Source normalization counts paths through distinct creation links. Binary event SAN is the paper model. Counted ownership and weighted aggregated edges are study adaptations. Default activity coupling 0.5 comes from the reference synthetic setting. Small score perturbations can reorder exact ties. Historical submitted code is unknown. See baseline_reference_equivalence.csv for observed tie-sensitive rank and metric differences.")

