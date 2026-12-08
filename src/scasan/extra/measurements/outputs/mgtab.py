"""Limited user-relation track on the official MGTAB release (no tweet IDs)."""
from io import BytesIO
from time import perf_counter
from zipfile import ZipFile
import resource

import numpy as np

from ..metrics import ranking
from ..runner import arrays,csvfile,filehash,jsonfile
from ..walks import incidence,_row_normalize,totals


def evaluate(archive,folder,c):
    import torch
    with ZipFile(archive) as z:
        def tensor(name):
            return torch.load(BytesIO(z.read(f"MGTAB/{name}.pt")),map_location="cpu",weights_only=True).numpy()
        y=tensor("labels_bot")
        endpoints=tensor("edge_index")
        edge_type=tensor("edge_type")
    n=len(y)
    if endpoints.shape!=(2,len(edge_type)) or not np.isin(y,[0,1]).all():
        raise ValueError("unexpected MGTAB tensor schema")
    sh=(n,n)
    common=[]
    for mask in (np.isin(edge_type,[0,1]),np.isin(edge_type,[0,1,2,3,4])):
        left,right=endpoints[:,mask]
        mat=incidence(left,right,np.ones(len(left)),sh)
        mat=(mat.maximum(mat.T)>0).astype(float)
        mat.setdiag(0)
        mat.eliminate_zeros()
        common.append(mat)
    active=totals(common[0])>0
    ids=np.arange(n)
    # Contiguous 70/20/10 split from GraphDetec/MGTAB Dataset.py.
    train=(ids<int(.7*n)) & active & (y==0)
    test=(ids>=int(.9*n)) & active
    if np.unique(y[test]).size!=2: raise ValueError("external test requires two classes")
    rows=[]
    checksum=filehash(archive)
    for r in range(c["core_repeats"]):
        rng=np.random.default_rng([c["seed"],r])
        seeds=rng.choice(np.flatnonzero(train),c["seed_count"],replace=False)
        for graph,mat in zip(("follow_union","follow_mention_reply_quote_union"),common):
            start=perf_counter()
            degree=totals(mat)
            trans=_row_normalize(mat)
            scar=mat*(.5/degree.max())
            built=perf_counter()-start
            for method in ("sybilrank","friendship","sybilscar_c"):
                start=perf_counter()
                prior=np.zeros(n)
                prior[seeds]=.4 if method=="sybilscar_c" else 1/len(seeds)
                state=prior.copy()
                maximum=int(np.ceil(np.log2(n))) if method=="sybilrank" else c["maximum"]
                for it in range(1,maximum+1):
                    if method=="sybilscar_c": new=prior+state@scar
                    else:
                        new=state@trans
                        if method=="friendship": new=.9*new+.1*prior
                    residual=np.linalg.norm(state-new)
                    state=new
                    if method!="sybilrank" and residual<=c["epsilon"]: break
                prop=perf_counter()-start
                score=state if method=="sybilscar_c" else np.divide(state,degree,out=np.zeros(n),where=degree>0)
                metrics,_=ranking(y,score,test)
                path=folder/"raw/external_scores"/f"mgtab-{graph}-{method}-{r}.npz"
                arrays(path,user_ids=ids,labels=y,eval_mask=test,seed_mask=np.isin(ids,seeds),scores=score,
                       score_direction="higher_is_human")
                rows.append(dict(dataset="MGTAB",archive_sha256=checksum,method=method,graph=graph,repeat=r,
                                 eval_scope="official_test_active_follow",iterations=it,build_seconds=built,
                                 propagation_seconds=prop,final_residual=residual,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                 undirected_edges=mat.nnz//2,scores_path=str(path.relative_to(folder)),**metrics))
    csvfile(folder/"summary/external_dataset_metrics.csv",rows)
    jsonfile(folder/"external_status.json",dict(status="completed",dataset="MGTAB",n_users=n,n_bots=int(y.sum()),
             n_humans=int(n-y.sum()),tested_users=int(test.sum()),tested_bots=int(y[test].sum()),runs=len(rows),
             checksum=checksum,license="CC BY-NC-ND 4.0",source="https://github.com/GraphDetec/MGTAB",
             edge_counts=np.bincount(edge_type).tolist(),split="official contiguous 70/20/10; same active test mask on both graphs",
             scope="User-level relation baselines on real Twitter bot labels. The archive has no per-tweet owners or source IDs for a full ScaSAN run."))

