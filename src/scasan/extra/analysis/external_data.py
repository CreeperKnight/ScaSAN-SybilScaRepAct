"""Account labels and event relations from the academic Cresci-2015 release."""
import io
import re
import json
import resource
import tarfile
import zipfile
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve
from .extensions import score,belief,dual
from scasan.graph import ActivityGraph
from scasan.extra.measurements.baselines import FriendshipWalk,train_gcn
from scasan.extra.measurements.data import derive,digest
from scasan.extra.measurements.metrics import ranking
from scasan.extra.measurements.runner import arrays,filehash,jsonfile
from scasan.extra.measurements.walks import represent,iterate

CRESCI="https://botometer.osome.iu.edu/bot-repository/datasets/cresci-2015/cresci-2015.csv.tar.gz"
GROUPS={"E13":False,"TFP":False,"FSF":True,"INT":True,"TWT":True}


def chunks(z,table,cols):
    member=next(x for x in z.namelist() if "__MACOSX" not in x and Path(x).name==table+".csv")
    with z.open(member) as f:
        yield from pd.read_csv(f,usecols=cols,dtype=str,encoding="latin1",keep_default_na=False,chunksize=50000)


def networks(path):
    groups={}
    with tarfile.open(path,"r:gz") as t:
        for m in t:
            group=Path(m.name).name.split(".")[0].upper()
            if group in GROUPS and m.name.lower().endswith(".zip"):
                groups[group]=zipfile.ZipFile(io.BytesIO(t.extractfile(m).read()))
    if set(groups)!=set(GROUPS): raise ValueError("incomplete Cresci partitions: "+str(sorted(groups)))
    users={};handles={};conflicts=set();ambiguous_handles=set()
    for name,z in groups.items():
        for df in chunks(z,"users",["id","screen_name"]):
            for uid,handle in zip(df.id,df.screen_name):
                if uid in users and users[uid]!=GROUPS[name]:conflicts.add(uid)
                handle=handle.lower()
                if handle in handles and handles[handle]!=uid:ambiguous_handles.add(handle)
                users[uid]=GROUPS[name];handles[handle]=uid
    for uid in conflicts: del users[uid]
    for handle in ambiguous_handles:del handles[handle]
    ids=sorted(users,key=lambda s:(users[s],int(s))); idx={u:i for i,u in enumerate(ids)}
    links=[]
    for z in groups.values():
        for table in ("friends","followers"):
            for df in chunks(z,table,["source_id","target_id"]):
                df=df[df.source_id.isin(idx)&df.target_id.isin(idx)&(df.source_id!=df.target_id)]
                links.extend(zip(df.source_id.map(idx),df.target_id.map(idx)))
    a,b=np.array(links,dtype=int).T;n=len(ids)
    adj=sparse.csr_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(n,n));adj.data[:]=1
    num,cc=connected_components(adj,directed=False)
    keep=np.flatnonzero(cc==np.bincount(cc).argmax());adj=adj[keep][:,keep]
    ids=[ids[i] for i in keep];ix={u:j for j,u in enumerate(ids)};y=np.array([users[u] for u in ids])
    if len(np.unique(y))<2:raise ValueError("largest connected component has one class")
    handle={k:ix[u] for k,u in handles.items() if u in ix}
    # Restrict mentions to explicit @handles matching the observed labelled-user snapshot.
    pat=re.compile(r"(?<![A-Za-z0-9_])@([A-Za-z0-9_]{1,15})")
    owners=[];kinds=[];event_ids=[];sources=[];mr=[];mc=[];seen=set();dupes=0;total=0;reported_mentions=0
    for z in groups.values():
        for df in chunks(z,"tweets",["id","user_id","text","retweeted_status_id","num_mentions"]):
            total+=len(df);df=df[df.user_id.isin(ix)]
            for uid,user,text,source,mentions in df[["id","user_id","text","retweeted_status_id","num_mentions"]].itertuples(index=False,name=None):
                if not uid.isdigit():continue
                eid=int(uid)
                if eid in seen:dupes+=1;continue
                seen.add(eid);i=len(owners);owners.append(ix[user]);event_ids.append(eid)
                src=int(source) if source.isdigit() else 0
                kinds.append(bool(src) or bool(re.match(r"^\s*RT\s+@",text,re.I)));sources.append(src)
                reported_mentions+=int(mentions) if mentions.isdigit() else 0
                for m in set(pat.findall(text)):
                    j=handle.get(m.lower())
                    if j is not None:mr.append(i);mc.append(j)
    del seen
    owner=np.array(owners,int);kind=np.array(kinds,np.int8);sources=np.array(sources,np.int64);ev=np.array(event_ids,np.int64)
    sort=np.argsort(ev);loc=np.searchsorted(ev[sort],sources);ok=(sources>0)&(loc<len(ev))
    ok[ok]=ev[sort[loc[ok]]]==sources[ok]
    f=sparse.csr_matrix((np.ones(ok.sum()),(np.flatnonzero(ok),sort[loc[ok]])),shape=(len(ev),len(ev)))
    m=sparse.csr_matrix((np.ones(len(mr)),(mr,mc)),shape=(len(ev),len(ids)))
    info=dict(raw_users=n,ambiguous_labels_excluded=len(conflicts),ambiguous_handles_excluded=len(ambiguous_handles),raw_components=num,lcc_users=len(ids),lcc_bots=int(y.sum()),raw_tweet_rows=total,events=len(owner),
        duplicate_in_component=dupes,originals=int(sum(kind==0)),forwards=int(kind.sum()),forwards_with_source_id=int(sum(sources>0)),
        forward_source_joined=int(ok.sum()),forward_missing_rate=1-float(ok.sum())/max(1,int(kind.sum())),
        mention_relation_nnz=m.nnz,reported_mentions=reported_mentions,undirected_friend_edges=adj.nnz//2,
        user_coverage=len(ids)/n,source="Cresci-2015",group_policy="largest component of symmetrized observed user graph; no repair")
    return ActivityGraph(np.array(list(map(int,ids))),adj,owner,kind,m,f,int((~y).sum())),y,info


def prepared(st,path):
    import fcntl
    code=filehash(Path(__file__))
    dest=st.out/"private/cresci_graph"/(filehash(path)[:20]+"-"+code[:20])
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        meta=dest/"counts.json"
        if meta.is_file():
            g=ActivityGraph.load(dest)
            return g,np.arange(g.n_users)>=g.n_honest,json.loads(meta.read_text())
        g,y,info=networks(path);g.save(dest);jsonfile(meta,info)
        return g,y,info


def evaluate_external(st):
    p=Path("data/extra_external/cresci-2015.csv.tar.gz")
    prior=pd.read_csv(st.measurements/"summary/external_dataset_metrics.csv");prior["model_scope"]="user_relation_only"
    rechecked=[]
    for r in prior.itertuples():
        path=st.measurements/r.scores_path
        with np.load(path) as z:
            mask=z["eval_mask"];y=z["labels"];trust=z["scores"]
            assert not np.any(mask&z["seed_mask"])
            metrics,_=ranking(y,trust,mask)
            err=max(abs(metrics[k]-getattr(r,k)) for k in ("roc_auc","ap","pr_auc_trapezoid","precision_at_100"))
            assert err<=1e-10
            rechecked.append(dict(method=r.method,graph=r.graph,repeat=r.repeat,sha256=filehash(path),metric_error=err,mask_hash=digest(mask)))
    st.table("audit/mgtab_score_recheck.csv",rechecked)
    schema=[dict(dataset="MGTAB",model_scope="user_relation_only",source="https://github.com/GraphDetec/MGTAB",available=True,
                 evidence="Local graph tensors with account labels and seven user relation types; no event ownership/source archive.",
                 sha256=filehash(Path("data/mgtab/MGTAB.zip"))),
        dict(dataset="TwiBot-20",model_scope="unverified",source="https://github.com/BunsenFeng/TwiBot-20",available=False,
             evidence="Institutional access application; user timeline text and sampled user neighbors; source-ID coverage unmeasured."),
        dict(dataset="TwiBot-22",model_scope="unverified",source="https://github.com/LuoUndergradXJTU/TwiBot-22",available=False,
             evidence="Event and relation releases via institutional application; no authorized local copy."),
        dict(dataset="Cresci-2017",model_scope="partial_activity_model",source="https://arxiv.org/abs/2206.04564",available=False,
             evidence="Harmonized release contains post edges only; no user friendship graph in that benchmark.")]
    rows=[]
    if p.exists():
        g,y,info=prepared(st,p);scope="partial_activity_model" if info["forward_missing_rate"]>.5 or not g.mentions.nnz else "full_event_model"
        # Conservative coverage disclosure even when the walk itself can be executed.
        schema.append(dict(dataset="Cresci-2015",model_scope=scope,source=CRESCI,available=True,sha256=filehash(p),**{k:v for k,v in info.items() if k!="source"}))
        ids=np.arange(len(y));train,other=train_test_split(ids,test_size=.3,stratify=y,random_state=2025)
        val,test=train_test_split(other,test_size=2/3,stratify=y[other],random_state=2025)
        count=np.bincount(g.creators,minlength=len(y));mask=np.isin(ids,test)
        arrays(st.out/"private/cresci_split.npz",train=train,val=val,test=test,ids=g.user_ids)
        ag=represent(g,True);raw=represent(g,False)
        for r in range(5):
            rng=np.random.default_rng(derive(2025,101,r))
            good=rng.choice(train[(~y[train])&(count[train]>0)],10,False)
            bad=rng.choice(train[y[train]],10,False) if y[train].sum()>=10 else np.array([],int)
            balanced=["gcn","balanced_scar","sybilbelief_b20"] if len(bad) else []
            if len(bad) and count[bad].sum():balanced.append("sra_dual_seed_same_operator")
            for name in ["raw_san","raw_vua","agg_sra","friendship","sybilrank","sybilscar_c","sybilbelief",*balanced]:
                start=perf_counter();converged=None
                if name=="gcn":v=train_gcn(g,good,bad,np.random.default_rng(derive(2025,102,r)));iterations=100
                elif name.startswith("sybilbelief"):
                    v,iterations,res=belief(g.friendship,good,bad if name.endswith("_b20") else np.array([],int));converged=res<=.001
                elif name=="sra_dual_seed_same_operator":
                    s,a,z,res,_=dual(ag,good,bad);v=-s;iterations=a+z;converged=res<=.001
                elif name in ("sybilrank","sybilscar_c","balanced_scar"):
                    op=FriendshipWalk(g,good,name);sr=name=="sybilrank"
                    if name=="balanced_scar":op.seed[bad]=-.4
                    x,tr=iterate(op,np.finfo(float).tiny if sr else .001,int(np.ceil(np.log2(g.n_users))) if sr else 10000)
                    v=x/op.divisor;iterations=len(tr)
                    if not sr:converged=tr[-1][1]<=.001
                else:
                    v,_,iterations,res=score(ag if name=="agg_sra" else raw,good,name);converged=res<=.001
                elapsed=perf_counter()-start;metrics,_=ranking(y,v,mask,budgets=(10,50,100,500,1000))
                fpr,tpr,_=roc_curve(y[mask],-v[mask],drop_intermediate=False)
                cut=g.friendship[:g.n_honest,g.n_honest:].sum()
                path=f"private/external_scores/cresci_{name}_{r}.npz";arrays(st.out/path,trust=v,labels=y,eval_mask=mask)
                rows.append(dict(dataset="Cresci-2015",method=name,model_scope=scope,graph="labelled_account_lcc",repeat=r,track="B20" if name in balanced else "H10",
                    mask_hash=digest(mask),honest_seed_hash=digest(np.sort(good)),iterations=iterations,converged=converged,eval_scope="frozen_stratified_test",
                    scores_path=path,propagation_seconds=elapsed,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    conductance=cut/min(g.friendship[:g.n_honest].sum(),g.friendship[g.n_honest:].sum()),**metrics,
                    **{f"recall_fpr_{cap}":max(tpr[fpr<=cap]) for cap in st.cfg["fpr_limits"]}))
            print("Cresci-2015",r,flush=True)
    else: schema.append(dict(dataset="Cresci-2015",source=CRESCI,available=False,evidence="local archive missing"))
    st.table("audit/dataset_schema_coverage.csv",schema)
    st.table("summary/external_dataset_metrics.csv",pd.concat([prior,pd.DataFrame(rows)],ignore_index=True))

