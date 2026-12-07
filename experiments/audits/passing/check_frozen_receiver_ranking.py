"""Prospective check of the frozen completion-weighted pass values on two medium policies."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import sys
import time

import numpy as np

from audit_pass_value_receivers import audit
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_regain_first_headings import OUT as CHAMPION
from compare_roster_passing import OUT as ROSTER
from estimate_paired_pass_returns import effect, verify
from evaluate_inkling import DecisionCache
from match_store import save
from paired_pass_returns import engine
from score_expected_receiver_returns import OUT as MODEL, MODES, averaged, probabilities, read_case

OUT=MODEL/"prospective"
GROUPS=("ranking-policy","first-touch-policy")


def sources():
    champion=Path(json.loads((CHAMPION/"qualification.json").read_text())["path"])
    return dict(zip(GROUPS,[sorted((ROSTER/"development/usual").glob("match-*.json")),sorted(champion.glob("match-*.json"))],strict=True))


def design():
    OUT.mkdir(exist_ok=True)
    parts=sources()
    used=json.loads((MODEL/"design.json").read_text())
    reserved=set(sum([used[k] for k in ("attempt_training","attempt_test","receipt_training")],[]))
    seeds=[p.stem for ps in parts.values() for p in ps]
    assert len(seeds)==len(set(seeds))==40 and not reserved.intersection(seeds)
    frozen_json(OUT/"design.json",dict(groups={k:[str(p) for p in ps] for k,ps in parts.items()},
        model_sha256=sha256((MODEL/"model.json").read_bytes()).hexdigest(),method=
        "Before generating alternate outcomes, freeze the existing three scoring variants. Sample one eligible "
        "state per match, independently of scores, and try both headings with a short ground, long ground and "
        "high pass from the same engine snapshot. Continue for 30 seconds with the source policy, and to the "
        "whistle for the reference versus one uniformly preselected alternative. Complete 20 new matched "
        "positions from each of two medium policies. Verify expected receipt against the native kick and first "
        "possession, and replay the final state hashes. Primary comparison is player-and-position vs nearest "
        "short pass, all six choices. Report separate location and role ablations. A positive lower 95 percent "
        "paired interval and no extra goals conceded is the condition for a new full-match prompt trial."))


def generate():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    parts=sources()
    cp=(parts[GROUPS[0]][0].parent/"sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",cp)
    try:
        for group,ps in parts.items():
            assert (ps[0].parent/"sampler-checkpoint.txt").read_text().strip()==cp
            cases=collect(ps,group,cache,OUT,__file__)
            assert len(cases)==20
            print(group,"replayed",len(cases),flush=True)
    finally:
        cache.db.close()


def check_case(job):
    group,p=job
    output=OUT/"verified"/p.name
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        return json.loads(output.read_text())
    dest=MODEL/"contacts"/p.name
    if not dest.exists():
        save(dest,audit((group,p,OUT)))
    verify(p,stage=group,source=OUT,all_arms=True)
    row=read_case((group,p,OUT))
    save(output,row)
    return row


def watch():
    pending={(group,p) for group,paths in sources().items() for p in paths}
    active={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        while pending or active:
            for task in sorted(pending):
                if len(active)>=2:
                    break
                group,p=task
                if (OUT/group/p.name.replace("match-","seed-")).exists():
                    active[pool.submit(check_case,task)]=task
                    pending.remove(task)
            for f in list(active):
                if f.done():
                    f.result()
                    del active[f]
            if pending or active:
                time.sleep(1)
    report()


def report():
    data=[]
    model=json.loads((MODEL/"model.json").read_text())
    for group,paths in sources().items():
        with ProcessPoolExecutor(max_workers=2) as pool:
            cases=list(pool.map(check_case,[(group,p) for p in paths]))
        data.extend(cases)
    all_scores={}
    for mode_i,mode in enumerate(("nearest",*MODES)):
        changes=[]; out=[0,0]; final_diff=[]; final=[0,0]; chosen=[]; named=0; first_opponent=0
        for r in data:
            opts=r["opts"]
            p=probabilities(opts,model["completion"],model["interception_after_failed_target"])
            v=[]
            for i,o in enumerate(opts):
                a=averaged(model["receipt_cells"],o["cells"][:mode_i+2])
                b=[averaged(model["other_returns"],[c,c+"/"+o["origin"]]) for c in ("intercept","other")]
                v.append(float(p[i]@np.array([a,*b])) if mode_i else 0.)
            j=int(np.argmax(v))
            named+=opts[j]["category"]=="named"
            first_opponent+=opts[j]["category"]=="intercept"
            chosen.append(j)
            for k in (0,1):
                out[k]+=opts[j]["thirty"][k]
            a,b=opts[j]["thirty"];c,d=opts[0]["thirty"]
            changes.append((a-b)-(c-d))
            j=r["pair"] if v[r["pair"]]>v[0] else 0
            a,b=opts[j]["final"];c,d=opts[0]["final"]
            final_diff.append((a-b)-(c-d));final[0]+=a;final[1]+=b
        all_scores[mode]=dict(goals=out,effect=effect(changes),by_source={group:effect(changes[n*20:n*20+20]) for n,group in enumerate(GROUPS)},
            changed=sum(j!=0 for j in chosen),reached_named=named,intercepted=first_opponent,goals_to_whistle=final,final_effect=effect(final_diff))
    passed=(all_scores["player"]["effect"]["interval"][0]>0 and all_scores["player"]["goals"][1]<=all_scores["nearest"]["goals"][1])
    save(OUT/"result.json",dict(positions=len(data),verified_attempts=6*len(data),scores=all_scores,passed=passed))
    print("prospective",len(data),{k:v["goals"] for k,v in all_scores.items()},passed,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3],destination=OUT,full_pair=True)
    else:
        design()
        if sys.argv[1]=="generate":
            generate()
        elif sys.argv[1]=="watch":
            watch()
        else:
            report()
