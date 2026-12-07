"""Check the existing danger forecast before applying it to first-time passes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from concession_risk import features,predict
from demonstration_scout import weights
from first_time_regain_outlet import choice
from match_store import load_match,save
from test_cover_behind_keeper import archives
from test_first_time_regain_outlet import OUT as PARENT

OUT=PARENT/"danger-gated"


def check(path):
    g=load_match(path);cfg=g["features"]["concession_risk"];rs=g["decisions"];counts={"high":Counter(),"lower":Counter()}
    params=weights(cfg["path"],cfg["sha256"])
    # At most one eligible state within each 15-second goal window.
    last=-150
    for i,r in enumerate(rs[:-150]):
        if i-last<150 or r.get("target_comparison") or not choice(rs,i,r["reply"],"early"):
            continue
        last=i;s=r["state"];x=features(s)
        high=x is not None and predict(x,params)>=cfg["threshold"]
        a=counts["high" if high else "lower"];a["positions"]+=1
        a["concessions"]+=rs[i+150]["state"]["score"][1]-s["score"][1]
    return counts


def main():
    OUT.mkdir(exist_ok=True)
    paths=list(archives())
    with ProcessPoolExecutor(max_workers=3) as pool:
        samples=list(pool.map(check,paths))
    groups={k:sum((d[k] for d in samples),Counter()) for k in ("high","lower")}
    passed=(groups["high"]["concessions"]>=5 and groups["high"]["concessions"]*groups["lower"]["positions"]>
            groups["lower"]["concessions"]*groups["high"]["positions"])
    save(OUT/"risk-check.json",dict(matches=len(paths),counts=groups,passed=passed))
    print("danger forecast",len(paths),groups,passed,flush=True)


if __name__=="__main__":
    main()
