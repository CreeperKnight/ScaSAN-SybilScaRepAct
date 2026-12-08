"""Unknown-only ranking metrics, with expected confusion counts across tied scores."""
import numpy as np


def ranking(labels, trust, mask, budgets=(100,500,1000)):
    labels, trust, mask = np.asarray(labels),np.asarray(trust,dtype=float),np.asarray(mask)
    if labels.ndim!=1 or labels.shape!=trust.shape or mask.shape!=trust.shape or mask.dtype!=bool:
        raise ValueError("labels, scores and boolean evaluation mask must align")
    y=labels[mask]
    if not np.isin(y,[0,1]).all() or not np.isfinite(trust[mask]).all() or np.unique(y).size!=2:
        raise ValueError("evaluation requires finite scores and two binary classes")
    order=np.argsort(trust[mask],kind="stable")
    ordered=trust[mask][order]
    ends=np.r_[np.flatnonzero(ordered[1:]!=ordered[:-1])+1,ordered.size]
    tp=np.r_[0,y[order].cumsum()[ends-1]]
    counts=np.r_[0,ends]
    fp=counts-tp
    precision=np.r_[1.,tp[1:]/ends]
    recall=tp/tp[-1]
    areas=(precision[1:]+precision[:-1])/2
    result=dict(n_eval=y.size,n_positive=int(tp[-1]),prevalence=y.mean(),
                roc_auc=float(np.sum(np.diff(fp/fp[-1])*(recall[1:]+recall[:-1])/2)),
                ap=float(np.diff(recall)@precision[1:]),pr_auc_trapezoid=float(np.diff(recall)@areas))
    for k in budgets:
        if k<1: raise ValueError("budget must be positive")
        hits=float(np.interp(k,counts,tp)) if k<=y.size else None
        result.update({f"precision_at_{k}":None if hits is None else hits/k,
                       f"recall_at_{k}":None if hits is None else hits/tp[-1],
                       f"f1_at_{k}":None if hits is None else 2*hits/(k+tp[-1])})
    return result,dict(threshold=-ordered[ends-1],precision=precision[1:],recall=recall[1:])

