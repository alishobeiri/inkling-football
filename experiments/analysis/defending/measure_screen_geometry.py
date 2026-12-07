"""Check whether the defender actually closes the next pass from identical first-divergence states."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
import json,re,sys,statistics
from audit_final_receptions import OUT
from match_store import load_match,save
from tactical_context import xy

def mpos(p):return tuple(t*54.4 for t in xy(p))
def lane_gap(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1];length=max(.001,dx*dx+dy*dy)
    frac=max(0,min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/length))
    return dist(p,(a[0]+frac*dx,a[1]+frac*dy))
def one(example):
    path=Path(example["path"]);base=load_match(path.parent.parent/"usual"/path.name);alt=load_match(path)
    i=example["tick"];assert base["decisions"][i]["state"]==alt["decisions"][i]["state"]
    mat=re.search(r"receiver #(\d+)\. The next open option is their #(\d+)",example["text"]);primary,second=map(int,mat.groups())
    start=alt["decisions"][i]["state"];n=start["active"];outcomes={}
    for label,g in (("usual",base),("screen",alt)):
        rows=g["decisions"];traj=[]
        for t in range(i,min(i+9,len(rows))):
            s=rows[t]["state"]
            if s["mode"]!="normal" or s["score"]!=start["score"]:break
            origin,dest=(mpos(s["theirs"][k]) for k in (primary,second))
            m=mpos(s["ours"][n])
            traj.append(dict(age=t-i,gap=lane_gap(m,origin,dest),to_runner=dist(m,dest),active=s["active"],pos=s["possession"]))
        outcomes[label]=traj
    return dict(level=example["level"],seed=example["seed"],tick=i,primary=primary,secondary=second,original_shirt=n,
        buttons={l:v["key"] for l,v in example["counts"].items()},tracks=outcomes)
def run(stage):
    folder=OUT/"full-second"/stage;examples=json.loads((folder/"example-positions.json").read_text())
    with ProcessPoolExecutor(max_workers=2) as pool:records=list(pool.map(one,examples))
    out={}
    for t in (2,4,8):
        diffs=[]
        for r in records:
            a,b=[r["tracks"][k] for k in ("usual","screen")]
            if min(len(a),len(b))<=t:continue
            diffs.append(b[t]["gap"]-a[t]["gap"])
        if diffs:out[t]=dict(pairs=len(diffs),mean_m=round(statistics.mean(diffs),3),median_m=round(statistics.median(diffs),3),
            nearer_by_half_m=sum(v<-.5 for v in diffs),farther_by_half_m=sum(v>.5 for v in diffs))
    save(folder/"screen-geometry.json",dict(method="First different native input in each seed with identical starting observations. Track the original defender against the line segment from the forecast first receiver to the named second option, even if automatic control subsequently changes. Distances compare corresponding native times before a score or stoppage. Negative differences mean closer to the lane.",delta_lane_gap=out,records=records));print(out,flush=True)
if __name__=="__main__":run(sys.argv[1])
