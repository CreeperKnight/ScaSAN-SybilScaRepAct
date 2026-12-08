"""Event-preserving transformations of the offline benchmark graph."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from scasan.graph import ActivityGraph
from scasan.preprocess import connect_to_largest_component
from .walks import incidence, totals


def derive(seed, stream, repeat):
    return int(np.random.SeedSequence([seed, stream, repeat]).generate_state(1)[0])


def digest(array):
    return sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def subset(g, users, *, repair=False, rng=None):
    ids = np.flatnonzero(np.isin(g.creators, users))
    index = np.full(g.n_users, -1, dtype=np.int64)
    index[users] = np.arange(users.size)
    friends = g.friendship[users][:,users]
    if repair:
        friends = connect_to_largest_component(friends, rng)
    return ActivityGraph(g.user_ids[users], friends, index[g.creators[ids]], g.kinds[ids],
                         g.mentions[ids][:,users], g.follows[ids][:,ids], int((users<g.n_honest).sum()))


def copy_block(honest, selected, seed):
    if honest.n_users != honest.n_honest:
        raise ValueError("copy_block requires the pure honest graph")
    block = subset(honest, selected, repair=True, rng=np.random.default_rng(seed))
    return ActivityGraph(np.r_[honest.user_ids,-1-np.arange(selected.size)],
                         sparse.block_diag((honest.friendship,block.friendship),format="csr"),
                         np.r_[honest.creators,honest.n_users+block.creators],
                         np.r_[honest.kinds,block.kinds],
                         sparse.block_diag((honest.mentions,block.mentions),format="csr"),
                         sparse.block_diag((honest.follows,block.follows),format="csr"),honest.n_users)


def blocks(honest, original, seed, extra=3):
    counts = np.bincount(honest.creators,minlength=honest.n_users)
    width = len(original)
    rolling = np.lib.stride_tricks.sliding_window_view(counts,width).mean(axis=1)
    distance = np.abs(rolling/counts.mean()-1)
    rng = np.random.default_rng(seed)
    used = np.zeros(honest.n_users,dtype=bool)
    used[original] = True
    selected = [original]
    for _ in range(extra):
        cum = np.r_[0, np.cumsum(used)]
        valid = cum[width:]==cum[:-width]
        if not valid.any():
            raise ValueError("insufficient non-overlapping blocks")
        for tol in (.05,.1,.2,np.inf):
            candidates = np.flatnonzero(valid & (distance<=tol))
            if candidates.size: break
        start = int(rng.choice(candidates)) if np.isfinite(tol) else int(np.argmin(np.where(valid,distance,np.inf)))
        window = np.arange(start,start+width)
        selected.append(window)
        used[window] = True
    return selected


def cut_stats(g):
    h = g.n_honest
    matrix = g.friendship
    cut = float(matrix[:h,h:].sum())
    vol_h, vol_s = float(matrix[:h].sum()),float(matrix[h:].sum())
    internal_s = (vol_s-cut)/2
    return dict(cut=cut,internal_h=(vol_h-cut)/2,internal_s=internal_s,vol_s=vol_s,vol_h=vol_h,
                conductance=cut/min(vol_h,vol_s) if min(vol_h,vol_s)>0 else None,
                cut_per_sybil=cut/(g.n_users-h),cut_over_internal=cut/internal_s if internal_s else None,
                cut_over_vol_s=cut/vol_s if vol_s else None)


def volumes(g):
    honest = g.creators < g.n_honest
    output = []
    for left, right in ((True,True),(False,False),(True,False),(False,True)):
        users = slice(None,g.n_honest) if right else slice(g.n_honest,None)
        output.append(float(g.mentions[honest==left,users].sum()+g.follows[honest==left][:,honest==right].sum()))
    return np.array(output)


def attacked(g, vfa, xi, zeta, seeds, *, uniform=False, natural_likes=None):
    """Generate one typed event ledger per graph from three independent streams."""
    h,n,k = g.n_honest,g.n_users,g.n_activities
    counts = np.bincount(g.creators,minlength=n)
    eligible = np.arange(h) if uniform else np.flatnonzero(counts[:h]<=np.median(counts[:h]))
    if g.friendship[:h,h:].nnz:
        raise ValueError("offline attack sampling requires an unbridged base graph")
    rng = np.random.default_rng(seeds[0])
    ids = rng.choice(eligible.size*(n-h),size=vfa,replace=False)
    u,v = eligible[ids//(n-h)],h+ids%(n-h)
    ledger = {"friend":np.stack((u,v))}
    friend = g.friendship + incidence(np.r_[u,v],np.r_[v,u],np.ones(2*vfa),(n,n))
    base_volumes = volumes(g)
    if natural_likes is not None:
        for mat in natural_likes:
            base_volumes[:2] += [mat[:h,:h].sum(),mat[h:,h:].sum()]
    mentions,follows = g.mentions,g.follows
    for incoming,scale,volume,rng_seed in zip((True,False),(xi,zeta),base_volumes[:2],seeds[1:]):
        rng = np.random.default_rng(rng_seed)
        source = np.flatnonzero((g.creators<h)==incoming)
        targets = np.flatnonzero((g.creators<h)!=incoming)
        senders = np.arange(h) if incoming else np.arange(h,n)
        users = np.arange(h,n) if incoming else np.arange(h)
        draw = rng.integers(2 if natural_likes is None else 3,size=int(np.ceil(scale*volume)))
        for index,relation in enumerate(("mention","follow","like")):
            m = np.sum(draw==index)
            if relation=="like":
                a,b=rng.choice(senders,m),rng.choice(targets,m)
            elif relation=="mention":
                a,b=rng.choice(source,m),rng.choice(users,m)
                mentions = mentions + incidence(a,b,np.ones(m),(k,n))
            else:
                a,b=rng.choice(source[g.kinds[source]==1],m),rng.choice(targets,m)
                follows = follows + incidence(a,b,np.ones(m),(k,k))
            ledger[("incoming_" if incoming else "outgoing_")+relation] = np.stack((a,b))
    return replace(g,friendship=friend,mentions=mentions,follows=follows),ledger,base_volumes


def aggregate_likes(rep, original, ledger):
    g=rep.graph
    # Columns follow sorted (kind, owner); natural like matrices store target owner/kind.
    natural=sparse.hstack([matrix[:,g.creators[g.kinds==i]] for i,matrix in enumerate(original)],format="csr")
    for direction in ("incoming","outgoing"):
        user,act=ledger[direction+"_like"]
        natural += incidence(user,rep.raw_to_group[act],np.ones(user.size),natural.shape)
    return natural


def expand(g, factor, mechanism, seed):
    if factor == 1:
        return g
    rng=np.random.default_rng(seed)
    mentions, follows = [g.mentions],[g.follows]
    is_h = g.creators<g.n_honest
    for _ in range(1,factor):
        if mechanism=="repeat_existing":
            mentions.append(g.mentions)
            follows.append(g.follows)
            continue
        # Permute destinations within region (and activity kind for follow).
        # Each copy has a fresh set of activities and the same regional volumes.
        users=np.r_[rng.permutation(g.n_honest),g.n_honest+rng.permutation(g.n_users-g.n_honest)]
        acts=np.arange(g.n_activities)
        for region in (True,False):
            for kind in (0,1):
                ids=np.flatnonzero((is_h==region)&(g.kinds==kind))
                acts[ids]=rng.permutation(ids)
        m,f=g.mentions.tocoo(),g.follows.tocoo()
        mentions.append(incidence(m.row,users[m.col],m.data,m.shape))
        follows.append(incidence(f.row,acts[f.col],f.data,f.shape))
    return replace(g,creators=np.tile(g.creators,factor),kinds=np.tile(g.kinds,factor),
                   mentions=sparse.vstack(mentions,format="csr"),follows=sparse.block_diag(follows,format="csr"))


def graph_stats(rep):
    g=rep.graph
    d=totals(g.friendship)
    return dict(n_users=g.n_users,n_honest=g.n_honest,n_sybil=g.n_users-g.n_honest,
                state_dim=g.n_users+g.n_activities, represented_activities=g.n_activities,
                raw_activities=int(rep.ownership.sum()), zero_degree=int((d==0).sum()),
                inactive_users=int((np.bincount(g.creators,minlength=g.n_users)==0).sum()),
                active_created=int(np.unique(g.creators[g.kinds==0]).size),
                active_forwarded=int(np.unique(g.creators[g.kinds==1]).size),
                missing_source=int(((np.diff(g.follows.indptr)==0)&(g.kinds==1)).sum()),
                friendship_components=connected_components(g.friendship,directed=False,return_labels=False),
                friendship_csr_nnz=g.friendship.nnz,friendship_undirected=sparse.triu(g.friendship).nnz,
                creation_nnz=g.n_activities,creation_weight=rep.ownership.sum(),
                mention_nnz=g.mentions.nnz,mention_weight=g.mentions.sum(),
                follow_nnz=g.follows.nnz,follow_weight=g.follows.sum(),
                like_nnz=rep.likes.nnz if rep.likes is not None else 0,
                like_weight=rep.likes.sum() if rep.likes is not None else 0,
                **cut_stats(g))

