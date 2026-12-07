"""Score the coaches' new context against both physically verified continuations for each choice."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from audit_pre_receipt_motion import groups
from branch_return_run import collect
from coach_forward_lofts import OUT,wording
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from learn_forward_loft import OUT as STUDY
from match_store import load_match,save
from play_crowded_warning import read
from probe_forward_loft import setup_offer
import probe_incoming_receiver_policy as reactive
from sampling_protocol import MENU_SUFFIX
def system():
    instruction=(OUT/"fable.txt").read_text().strip().split("\n\n",1)[0]
    assert len(instruction.split())<=50 and "Press 6" in instruction and "Press h" in instruction
    return "You control @ in our half. "+instruction+MENU_SUFFIX
def metrics(rs):
    keys=("gf","ga","own_half_loss","outlet","advanced")
    sets={a:{k:sum(r[a][k] for r in rs) for k in keys} for a in ("current","coached")};a,b=sets.values()
    changed=sum(r["reply"]=="h" for r in rs);rejected=sum(r["reply"]=="6" for r in rs)
    good=changed>=5 and rejected>=1 and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>a["gf"]-a["ga"] and b["own_half_loss"]<=a["own_half_loss"]
    return dict(states=len(rs),loft=changed,carry=rejected,outcomes=sets,passed=good)
def cached_eval(mode,group,cache,sysmsg):
    folder=OUT/(mode+"-"+group);folder.mkdir(exist_ok=True);paths=groups()[group]
    def one(p):
        dst=folder/p.name
        if dst.exists():return read(dst)
        g=load_match(p);rs=[];ranks=read(STUDY/(mode+"-replay")/(mode+"-"+group)/p.name.replace("match-","seed-"))["records"]
        for r in ranks:
            assert r["chosen"]=="h"
            text=wording(g["decisions"],r["tick"]);key=cache.choose(text,sysmsg);assert key in ("6","h")
            arms=r["arms"];rs.append(dict(seed=g["seed"],tick=r["tick"],reply=key,
                current={k:arms["current"][k] for k in ("gf","ga","own_half_loss","outlet","advanced")},
                coached={k:arms["read" if key=="h" else "current"][k] for k in ("gf","ga","own_half_loss","outlet","advanced")}))
        save(dst,rs);return rs
    with ThreadPoolExecutor(5) as pool:cases=[z for batch in pool.map(one,paths) for z in batch]
    answer=metrics(cases);save(OUT/(mode+"-"+group+".json"),answer);print(mode,group,answer,flush=True);return answer
def main():
    sysmsg=system();gs=groups()
    frozen_json(OUT/"decision-study.json",dict(system=sysmsg,method="Use only Astra and Fable's standalone tactical paragraph. Present the carrier's own five-metre run clearance beside the lofted receiver's room. Re-query Inkling on positions where both native 30-second continuations are already verified. No reranking by future evidence. Evaluate on a separate exact-reference cohort and student-only cohort. If the student-only result is positive, run reactive paired simulations on the additional sixty random hard seeds; require at least five lofts, one carry, higher goal difference, no additional conceded and no extra home losses."))
    p=gs["second"][0];cp=(p.parent/"sampler-checkpoint.txt").read_text().strip();cache=DecisionCache(CACHE,"",cp);cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            sys2=cfg[k+"_system"];cache.specialists[sys2]=DecisionCache(CACHE,sys2,cfg[k]["sampler"])
    try:
        cached_eval("reference","first",cache,sysmsg);test=cached_eval("student","second",cache,sysmsg)
        if test["passed"]:
            rs=collect(gs["random"],"random",cache,OUT,__file__)
            rs=[dict(reply=r["chosen"],current=r["arms"]["current"],coached=r["arms"]["read"]) for r in rs]
            answer=metrics(rs);save(OUT/"random.json",answer);print("random",answer,flush=True)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);g=sys.argv[3];raw=setup_offer(p,g,"student")
        def coached(rows,i,key,m):
            if z:=raw(rows,i,key,m):return wording(rows,i),z[1]
        reactive.HORIZON=300;reactive.engine(p,g,OUT,system(),coached,model_path=CARRY/"model.json",observe_possession=True,observe_progress=True,possession_ticks=50)
    else:main()
