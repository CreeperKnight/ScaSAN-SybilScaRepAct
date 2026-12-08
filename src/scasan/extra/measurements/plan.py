"""Predeclared study design. A scene is a graph realization shared by all methods."""
from dataclasses import dataclass, replace
from itertools import product


@dataclass(frozen=True)
class Scene:
    study: str
    scenario: str
    vfa: int
    xi: float
    zeta: float
    repeat: int = 0
    variation: str = "paired"
    block: int = 0
    mechanism: str = "repeat_existing"
    m: int = 1
    users: int = 0
    protocol: str = "shared_relations"
    strategy: str = "low_activity"
    timing: int = 0
    beta: float = .04
    epsilon: float = .001
    norm: int = 2
    k: int = 0


STUDIES = {
    "smoke": ["smoke"], "core": ["core","k"], "robustness": ["isolate","blocks","sweep"],
    "scale": ["activity","timing","reference","legacy_timing"], "extended": ["components","users","joint","incoming_full","gnn"],
    "virtual-relations":["core","k"], "representation":["core","sweep"], "restart-protocol":["core","legacy_timing","incoming_full"],
    "ranking":["core"], "randomness":["core","isolate","sweep"], "network-blocks":["blocks"], "graph-size":["core","activity"],
    "activity-scaling":["activity"], "conductance":["sweep"], "stopping-rules":["timing","reference","legacy_timing"], "classical-baselines":["core"],
    "components":["components","incoming_full"], "user-scaling":["users"], "community-sampling":["joint"], "incoming-crossover":["sweep","incoming_full"],
    "graph-learning":["gnn"],
}

def scenes(config, section):
    defaults=Scene("core","D",*config["scenarios"]["D"])
    core=config["core_methods"]
    main=["raw_san","raw_vua","agg_vua","agg_sra","friendship"]
    scaled=["raw_san","raw_vua","agg_vua","agg_sra"]
    for study in STUDIES[section]:
        base=replace(defaults,study=study)
        if study=="smoke":
            yield base,core
        elif study in {"core","isolate","blocks","components","gnn","k"}:
            for scenario,params in config["scenarios"].items():
                point=replace(base,scenario=scenario,vfa=params[0],xi=params[1],zeta=params[2])
                if study=="k":
                    for k in range(1,6):
                        yield replace(point,k=k),["raw_san","raw_vua","raw_vau"]
                    continue
                if study=="blocks":
                    for b,r in product(range(config["extra_blocks"]+1),range(config["block_repeats"])):
                        yield replace(point,block=b,repeat=r),main
                    continue
                for r in range(config["core_repeats"] if study!="isolate" else config["robust_repeats"]):
                    if study=="core": yield replace(point,repeat=r),core
                    if study=="isolate":
                        for variation in ("seeds_only","events_only"):
                            yield replace(point,variation=variation,repeat=r),main
                    if study=="components":
                        variants=("no_user_restart","no_activity_restart","no_restart","self_fallback","equal_weights",
                                  "no_degree_norm","no_mention","no_source")
                        yield replace(point,repeat=r),["agg_sra"]+["agg_sra."+v for v in variants]
                    if study=="gnn": yield replace(point,repeat=r),["gcn","balanced_scar"]
        elif study in {"sweep","incoming_full"}:
            axes = ["vfa","xi","zeta"] if study=="sweep" else ["xi"]
            for axis in axes:
                for value in config[{"vfa":"friend_grid","xi":"incoming_grid","zeta":"outgoing_grid"}[axis]]:
                    for r in range(config["robust_repeats"]):
                        point=replace(base,scenario=f"{axis}_{value}",repeat=r,**{axis:value})
                        if study=="incoming_full":
                            yield replace(point,protocol="full_relations"),["agg_sra","agg_sra.no_likes","friendship"]
                        else:
                            yield point,["raw_san","raw_vua","agg_san","agg_vua","raw_sra","agg_sra","friendship"]
        elif study=="activity":
            for mechanism,m,t in product(("repeat_existing","new_relations"), config["activity_scales"],range(config["timing_repeats"])):
                yield replace(base,mechanism=mechanism,m=m,timing=t),scaled
        elif study=="users":
            for n,t in product(config["user_scales"],range(config["timing_repeats"])):
                yield replace(base,users=n,timing=t),scaled
        elif study=="timing":
            for beta,eps,t in product((.04,.3,.4),(.002,.001,.0005),range(config["timing_repeats"])):
                yield replace(base,beta=beta,epsilon=eps,timing=t),scaled
        elif study=="reference":
            for norm,eps in ((1,1e-10),(1,.001),(2,.001)):
                yield replace(base,norm=norm,epsilon=eps),scaled
        elif study=="legacy_timing":
            for t in range(config["timing_repeats"]):
                yield replace(base,timing=t),["legacy_san","raw_san","raw_vua","agg_sra"]
        elif study=="joint":
            for f,xi in product((1600,3200,12800),(.00002,.00032,.00128)):
                for strategy in ("uniform","low_activity"):
                    for r in range(config["core_repeats"]):
                        yield replace(base,scenario=f"{f}_{xi}",vfa=f,xi=xi,strategy=strategy,repeat=r),main
            for r in range(config["core_repeats"]):
                yield replace(base,scenario="high_outgoing",vfa=12800,xi=.00128,zeta=17.28,repeat=r),main

