"""Friendship baselines and a generic two-layer GCN in a separate labeled track."""
import numpy as np
from scipy import sparse
from .walks import _row_normalize, totals


class FriendshipWalk:
    def __init__(self,g,seeds,method):
        self.n=g.n_users
        self.seed=np.zeros(self.n)
        self.seed[seeds]=1/len(seeds)
        self.method=method
        degree=totals(g.friendship)
        self.divisor=degree
        if method in {"sybilscar_c","balanced_scar"}:
            # Positive residual = more honest; w_hat = 1/(4 d_max).
            self.transition=g.friendship * (.5/degree.max())
            self.divisor=np.ones(self.n)
            self.seed[seeds]=.4
        else:
            self.transition=_row_normalize(g.friendship)
        self.virtual_edges=0

    def initial(self):
        return self.seed.copy()

    def step(self,state):
        propagated=state@self.transition
        if self.method=="friendship": return .9*propagated+.1*self.seed
        if self.method=="sybilrank": return propagated
        return self.seed+propagated


def train_gcn(g,good,bad,rng):
    """Full-batch, structural features only. Binary cross-entropy on labeled training users."""
    degree=totals(g.friendship)
    acts=np.bincount(g.creators,minlength=g.n_users)
    mentions=totals(g.mentions,0)
    x=np.log1p(np.column_stack((degree,acts,mentions))).astype(float)
    x=(x-x.mean(axis=0))/np.maximum(x.std(axis=0),1e-9)
    adj=g.friendship+sparse.eye(g.n_users,format="csr")
    scale=sparse.diags(1/np.sqrt(totals(adj)))
    adjacency=(scale@adj@scale).tocsr()
    ax=adjacency@x
    train=np.r_[good,bad]
    y=np.r_[np.ones(len(good)),np.zeros(len(bad))]
    w1=rng.normal(0,.2,(3,16))
    w2=rng.normal(0,.2,16)
    for _ in range(100):
        z=ax@w1
        hidden=np.maximum(z,0)
        neighbors=adjacency[train]
        pooled=neighbors@hidden
        pred=1/(1+np.exp(-np.clip(pooled@w2,-35,35)))
        delta=(pred-y)/len(train)
        grad_w2=pooled.T@delta
        grad_z=(neighbors.T@delta)[:,None]*w2*(z>0)
        w1-=.05*(ax.T@grad_z)
        w2-=.05*grad_w2
    return (adjacency@np.maximum(ax@w1,0))@w2

