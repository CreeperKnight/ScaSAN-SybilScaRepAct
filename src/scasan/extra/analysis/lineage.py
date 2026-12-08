"""Supplemental fingerprints for imported code and durable stage inputs."""
from pathlib import Path
import json
from ..tasks import ANALYSIS_TASKS
from scasan.extra.measurements.runner import filehash,key

EXTRA={
    0:[],1:[],2:[],3:["reference"],4:["reference"],5:["reference"],6:[],
    7:["accuracy","reference"],8:["statistics","mechanism","reference"],
    9:["statistics","mechanism","reference"],10:["external_data","statistics","mechanism","reference"],
    11:["figures","writeups","lineage","grid_scores","external_data"],
}
UPSTREAM={3:[2],4:[2],5:[0],6:[0,1,2,3,4,5],7:[4,6],8:[6],9:[6],10:[0,1,4],11:list(range(11))}


def signature(st,i,module):
    package=Path(__file__).parent
    paths={package/(name+".py") for name in [module,"common",*EXTRA[i]]}
    paths.update(Path("src/scasan").glob("*.py"))
    paths.update(Path("src/scasan/extra/measurements").rglob("*.py"))
    paths.add(package.parent / "tasks.py")
    if i == 0:
        drivers = st.measurements / "driver_versions.json"
        paths.add(drivers)
        paths.update(st.source_root / name for name in {*json.loads(drivers.read_text()), *st.old["source_files"]})
    paths.update([st.measurements/"manifest.json",st.measurements/"raw/runs.csv",Path("configs/extra_analysis.yaml")])
    paths.update(Path(st.data).glob("*.npz"));paths.add(Path(st.data)/"sybil_window.npy")
    if i in (0,1,7):paths.update(Path("data/raw").glob("*.gz"))
    if i==10:
        paths.update(p for p in [Path("data/mgtab/MGTAB.zip"),Path("data/extra_external/cresci-2015.csv.tar.gz")] if p.exists())
    if i==11:paths.update(Path("tests").glob("test*.py"))
    inputs={str(p):filehash(p) for p in sorted(paths) if p.is_file()}
    for j in UPSTREAM.get(i,[]):
        p=st.out/"audit/stages"/f"{ANALYSIS_TASKS[j]}.json"
        if p.exists():inputs["upstream_"+str(j)]=filehash(p)
    return key(inputs)

