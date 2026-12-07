"""Give the outfielder a chance to redirect a queued defensive kick after an opposing touch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
import json
import sys

from audit_interrupted_passes import OUT as PARENT
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from player_context import KEY_TO_ACTION
from probe_moving_short_target import engine
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from trace_native_concessions import source

OUT=PARENT/"steer-up-the-touchline"
from interrupted_pass_aim import SYSTEM, opportunity, opening, follow


def scan(p):
    g=load_match(p);rs=g["decisions"];seen=set();es=[]
    for i,r in enumerate(rs):
        q=opportunity(rs,i,r["reply"])
        if q and q["start"] not in seen:
            seen.add(q["start"]);es.append(dict(seed=g["seed"],tick=i,**q))
    return es


def files(stage):
    if stage in ("archive_a","archive_b"):
        from probe_moving_short_target import paths
        return paths(stage)
    if stage=="official_other":
        return [p for p in sorted(source("official").glob("match-*.json")) if p.stem!="match-1291233906"]
    if stage=="focal":return [source("official")/"match-1291233906.json"]
    return sorted(source(stage).glob("match-*.json"))


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="On a wide, loose ball in our defensive end within three metres of the same outfielder, look back at most 19 ticks. Require that @ owned the ball and asked for a pass, then a rival had explicit possession, and @ has not regained it since. If the current proposed heading is inward or backward, give Inkling an upfield-and-outward heading alongside its original choice. Recheck up to eight ticks while the same pass remains pending. Identify opportunities without later native labels or outcomes. Test the replay of the observed across-goal pass separately, then use three disjoint twenty-fixture medium groups. Count goals within 13 seconds or to the first score, including all ordinary cases where no delayed kick actually occurs."))
    dest=OUT/(stage+"-positions.json")
    if not dest.exists():
        with ProcessPoolExecutor(max_workers=2) as pool:
            es=[r for group in pool.map(scan,files(stage)) for r in group]
        if stage=="focal":es=[r for r in es if r["start"]==1157]
        save(dest,es)
    return json.loads(dest.read_text())


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");es=plan(stage);seeds={e["seed"] for e in es};rs=[]
    ps=[p for p in files(stage) if int(p.stem[6:]) in seeds]
    if ps:
        db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:rs=collect(ps,stage,db,OUT,__file__)
        finally:db.db.close()
    assert len(rs)==len(es);cs={}
    for mode in ("usual","wide"):
        c=Counter()
        for r in rs:
            a=r["outcomes"][mode];c["changed"]+=a["buttons"][0]!=r["event"]["key"]
            for k in ("gf","ga","owned_ticks"):c[k]+=a[k]
        cs[mode]=c
    save(OUT/(stage+".json"),dict(positions=len(es),counts=cs,events=rs));print(stage,len(es),cs,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3],opening=opening,follow=follow,output=OUT,variant="wide")
    elif sys.argv[1]=="scan":
        for stage in sys.argv[2:]:print(stage,len(plan(stage)),flush=True)
    else:
        for stage in sys.argv[1:]:run(stage)
