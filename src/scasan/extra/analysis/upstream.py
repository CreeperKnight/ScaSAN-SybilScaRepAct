"""Read-only byte comparison with an independently fetched public source tree."""
import argparse
import subprocess
from pathlib import Path
from hashlib import sha256
from .common import Study
from scasan.extra.measurements.runner import filehash,jsonfile


def compare(st,repo):
    def git(*args):return subprocess.check_output(["git","-C",str(repo),*args])
    head=git("rev-parse","HEAD").decode().strip()
    names=git("ls-tree","-r","--name-only","-z",head).decode().strip("\0").split("\0")
    rows=[]
    for name in names:
        local=Path(name); data=git("show",head+":"+name)
        upstream=sha256(data).hexdigest();current=filehash(local) if local.is_file() else None
        rows.append(dict(path=name,upstream_sha256=upstream,local_sha256=current,status="equal" if current==upstream else "different" if current else "upstream_only"))
    for sub in ("src","scripts","tests","configs"):
        for p in sorted(Path(sub).rglob("*")):
            if p.is_file() and p.suffix in (".py",".sh",".yaml") and str(p) not in names:
                rows.append(dict(path=str(p),upstream_sha256=None,local_sha256=filehash(p),status="workspace_only"))
    st.table("audit/public_upstream_comparison.csv",rows)
    history=git("log","--all","--format=%H %cs %s").decode().splitlines()
    files=git("log","--all","--format=","--name-only").decode().splitlines()
    jsonfile(st.out/"audit/public_repository.json",dict(origin="https://github.com/CreeperKnight/ScaSAN-SybilScaRepAct",head=head,
        tags=git("tag","--list").decode().splitlines(),history=history,reachable_pdfs=sorted({s for s in files if s.lower().endswith(".pdf")}),
        submission_revision_identified=False,comparison="Committed upstream bytes compared against current working files without modifying either tree."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkout",type=Path);p.add_argument("--output",type=Path)
    args=p.parse_args();compare(Study(args.output),args.checkout)

