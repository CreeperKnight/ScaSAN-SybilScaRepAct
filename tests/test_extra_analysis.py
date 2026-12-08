import itertools
import numpy as np
import pytest
from scipy import sparse
from scipy.special import expit
from scasan.preprocess import _activities_from_walls
from scasan.extra.analysis.accuracy import strict_sra,stationary
from scasan.extra.analysis.audit import review,groups_auc
from scasan.extra.analysis.common import operator
from scasan.extra.analysis.reference import random_graph,ExplicitSAN
from scasan.extra.analysis.extensions import belief,dual
from scasan.extra.measurements.walks import represent


def test_wall_ties_blocks_reset_and_missing_history():
    walls=np.array([[1,1,1],[1,1,1],[1,1,2],[1,2,3],[1,2,4],[1,2,5],[2,1,1]])
    a=_activities_from_walls(walls,np.array([1,2]))
    assert a.kinds==[0,1,0] and a.creators==[0,1,0]
    assert a.mentions_u==[0] and a.follows_dst==[0] and len(a.lc_r)==1
    swapped=walls.copy();swapped[[2,3],2]=2
    b=_activities_from_walls(swapped[[0,1,3,2,4,5,6]],np.array([1,2]))
    assert len(b.kinds)>len(a.kinds)


@pytest.mark.parametrize("kw",[{"alpha":0},{"beta":0},{"gamma":0},{"alpha":.96},{"lambda1":0},{"gamma":float("nan")}])
def test_theorem_excludes_invalid(kw):
    with pytest.raises(ValueError):strict_sra(**kw)


def test_ties_straddle_budget():
    y=np.array([True,False,True,False]);s=np.zeros(4)
    m,b,_,_=review(y,s,[("K2",2),("K5",5)],[.01])
    assert m["roc_auc"]==.5 and b[0]["tp"]==1 and b[0]["min_tp"]==0 and b[0]["max_tp"]==2 and not b[1]["valid"]
    assert sum(x["contribution"] for x in groups_auc(y,s,np.array([0,1,1,0],bool)))==.5


def test_belief_tree_matches_enumeration():
    adj=sparse.diags([np.ones(3),np.ones(3)],[-1,1],shape=(4,4),format="csr")
    v,n,res=belief(adj,np.array([0]),np.array([3]))
    states=np.array([(1,a,b,0) for a,b in itertools.product((0,1),repeat=2)])
    weights=np.prod(np.where(states[:,1:]==states[:,:-1],.9,.1),axis=1)
    np.testing.assert_allclose(expit(v),weights@states/weights.sum(),rtol=1e-12)
    assert res==0 and n<=4


@pytest.mark.parametrize("mode",["none","vua","vau"])
def test_explicit_and_implicit_weighted(mode):
    g=random_graph(np.random.default_rng(298),22);rep=represent(g,True);s=np.unique(g.creators)[:2]
    name={"none":"san","vua":"vua","vau":"vau"}[mode]
    ref=ExplicitSAN(rep,s,mode,True,2,1); op=operator(rep,s,"agg_"+name+"_weighted",2)
    x=op.initial()
    for _ in range(7):
        y=op.step(x);np.testing.assert_allclose(ref.step(x),y,atol=1e-13);x=y
    with pytest.raises(ValueError):operator(rep,[],"agg_sra")
    inactive=np.flatnonzero(~np.isin(np.arange(g.n_users),g.creators))
    with pytest.raises(ValueError):operator(rep,inactive,"agg_sra")


def test_dense_stationary_and_dual_symmetry():
    g=random_graph(np.random.default_rng(22),20);rep=represent(g,True);s=np.unique(g.creators)[:2]
    op=operator(rep,s,"agg_sra")
    P=np.stack([op.step(row) for row in np.eye(len(op.initial()))])
    a=P.T-np.eye(len(P));a[-1]=1
    b=np.zeros(len(P));b[-1]=1
    np.testing.assert_allclose(stationary(op)[0],np.linalg.solve(a,b),atol=5e-12)
    proximity,*_=dual(rep,s,s);np.testing.assert_allclose(proximity,.5)


def test_cresci_event_identity_and_split_eligibility(tmp_path):
    import io
    import tarfile
    import zipfile
    from scasan.extra.analysis.external_data import networks,GROUPS
    assert set(GROUPS) == {"E13", "TFP", "FSF", "INT", "TWT"}
    p=tmp_path/"fixture.tar.gz"
    with tarfile.open(p,"w:gz") as t:
        for i,group in enumerate(GROUPS):
            body=io.BytesIO()
            with zipfile.ZipFile(body,"w") as z:
                z.writestr("users.csv",f"id,screen_name\n{i+1},user{i+1}\n")
                z.writestr("friends.csv",f"source_id,target_id\n{i+1},{(i+1)%5+1}\n")
                z.writestr("followers.csv","source_id,target_id\n")
                source=100 if i==1 else (999 if i==2 else 0)
                z.writestr("tweets.csv",f"id,user_id,text,retweeted_status_id,num_mentions\n{100+i},{i+1},@user2,{source},1\n")
            body.seek(0);member=tarfile.TarInfo(group+".csv.zip");member.size=len(body.getvalue());t.addfile(member,body)
    g,y,a=networks(p)
    assert g.n_users==5 and y.sum()==3 and g.mentions.nnz==5
    assert g.follows.nnz==1 and a["forward_missing_rate"]==.5

