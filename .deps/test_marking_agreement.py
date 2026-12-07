"""Compare menu-order stability with the measured outcome of marking in the same state."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache
from match_store import save
from train_wing_choices import BRANCH,COACHED,SOURCE,CACHE,cases


def measure(rows,cache):
    queries=sorted({c[n] for c in rows for n in ("normal_order","reverse_order")})
    with ThreadPoolExecutor(max_workers=8) as pool:answers=dict(zip(queries,pool.map(cache.choose,queries)))
    scores={name:Counter() for name in ("usual","normal_order","reverse_order","agreement_only")}
    for c in rows:
        a,b=[answers[c[k]] for k in ("normal_order","reverse_order")]
        f=c["facts"];assert all(k in (f["route"],f["usual"]) for k in (a,b))
        for name,k in (("usual",f["usual"]),("normal_order",a),("reverse_order",b),("agreement_only",a if a==b else f["usual"])):
            branch=c["outcomes"]["mark" if k==f["route"] else "usual"];base=c["outcomes"]["usual"]
            scores[name].update(windows=1,marked=int(k==f["route"]),gf=branch["gf"],ga=branch["ga"],
                                prevented=max(0,base["ga"]-branch["ga"]),introduced=max(0,branch["ga"]-base["ga"]))
    return scores


if __name__=="__main__":
    dest=BRANCH/"agreement";dest.mkdir(exist_ok=True)
    system=json.loads((COACHED/"features.json").read_text())["wing_marking"]["system"]
    cache=DecisionCache(CACHE,system,(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        for split in ("train","tune","test"):
            result=measure(cases(split),cache);save(dest/f"{split}.json",result)
            print(split,json.dumps(result),flush=True)
    finally:cache.db.close()
