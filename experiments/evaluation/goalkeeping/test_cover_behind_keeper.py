"""Compare two recovery destinations while the goalkeeper challenges the attacker."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import shutil
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from compare_first_outlet_under_pressure import OUT as OUTLET
from compare_regain_first_headings import player as reference, run
from compare_space_before_pass import engine
from confirm_regain_outlet_by_score import OUT as LEAD
from cover_behind_keeper import SYSTEM, choice, situation
from evaluate_inkling import DecisionCache
from match_store import load_match, save
from review_loft_concessions import origin
from test_receivers_in_motion import OUT as RECEIPT

OUT = RECEIPT.parent / "cover-behind-keeper"
MODES = ("usual", "post", "screen")
SEEDS = {"development": list(range(18125,18145)), "confirmation": list(range(18145,18165))}


def archives():
    for root in (RECEIPT, RECEIPT/"closing-pressure", OUTLET, LEAD):
        for stage in SEEDS:
            yield from sorted((root/stage/"usual").glob("match-*.json"))


def sample(rows,seed):
    events=[]
    for i,r in enumerate(rows[:-300]):
        if r.get("target_comparison") or (events and i-events[-1]<25):
            continue
        if choice(rows,i,r["reply"],"post") and choice(rows,i,r["reply"],"screen"):
            events.append(i)
    return Random(19047+seed).choice(events) if events else None


def player(mode):
    base=reference("space")
    if mode=="usual":
        return base
    dest=OUT/"players"/mode
    dest.mkdir(parents=True,exist_ok=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(keeper_cover=mode,keeper_cover_system=SYSTEM)
    frozen_json(dest/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (dest/name).exists():
            shutil.copyfile(base/name,dest/name)
        assert (base/name).read_bytes()==(dest/name).read_bytes()
    return dest


def audit():
    counts=Counter()
    goals=[]
    for path in archives():
        g=load_match(path)
        rows=g["decisions"]+[dict(state=g["final_state"])]
        counts["games"]+=1
        for t in range(1,len(rows)):
            if rows[t]["state"]["score"][1]==rows[t-1]["state"]["score"][1]:
                continue
            start=origin(rows,t)
            ticks=[i for i in range(max(t-50,start["tick"]),t) if situation(rows[i]["state"])]
            free=[i for i in ticks if not rows[i].get("target_comparison") and
                  choice(rows,i,rows[i]["reply"],"post")]
            counts[start["kind"]]+=1
            goals.append(dict(seed=g["seed"],tick=t,origin=start["kind"],keeper_exposed_ticks=ticks,
                              new_decision_ticks=free))
    report=dict(counts=counts,goals=goals,conceded=len(goals),
                keeper_exposed=sum(bool(g["keeper_exposed_ticks"]) for g in goals),
                different_button_available=sum(bool(g["new_decision_ticks"]) for g in goals))
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/"concession-coverage.json",report)
    print({k:v for k,v in report.items() if k!="goals"},flush=True)


def compare():
    from dotenv import load_dotenv
    paths=list(archives())[:60]
    assert len({p.name for p in paths})==len(paths)==60
    for mode in MODES:
        player(mode)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,archives=list(map(str,paths)),system=SYSTEM,method=
        "Use one random eligible spell in each of 60 archived medium matches, chosen from past and current frames only. "
        "Both alternative buttons must differ from the incumbent. The goalkeeper is already engaging an opponent. "
        "Inkling may recover to the exposed post, or in the separate arm to the exposed shooting lane nearer the keeper. "
        "Leave control with Inkling on every tick, including following a recovery. Replay thirty seconds, verifying six "
        "state hashes per arm. Count regain in five seconds before any restart, goals through fifteen and thirty seconds, "
        "and changed opening buttons. Advance each arm that changes at least four opening buttons. Compare the same "
        "twenty full medium games per arm. Require a strict improvement in clean wins or goals against, no fewer wins or "
        "clean wins, no extra concessions and at least ninety percent of incumbent scoring. Replicate on twenty new seeds, "
        "then official medium qualification. Hard requires twenty verified clean medium wins."))
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases=collect(paths,"branches",cache,OUT,__file__)
    finally:
        cache.db.close()
    report={}
    for mode in MODES:
        arms=[r["arms"][mode] for r in cases]
        report[mode]=dict(n=len(arms),
            changed=sum(a["buttons"][0]!=r["arms"]["usual"]["buttons"][0] for a,r in zip(arms,cases)),
            regain_5s=sum(a["regain_before_restart"] is not None and a["regain_before_restart"]<=50 for a in arms),
            goals_15s=[sum(a["goals_15s"][j] for a in arms) for j in (0,1)],
            goals_30s=[sum(a["goals"][j] for a in arms) for j in (0,1)])
    save(OUT/"branches.json",report)
    print("branches",report,flush=True)
    modes=["usual",*[m for m in MODES[1:] if report[m]["changed"]>=4]]
    if len(modes)<2:
        return
    for stage in SEEDS:
        best=run(stage,modes,OUT,SEEDS,player)
        if best is None:
            return
        modes=["usual",best]
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path,result=qualification(OUT/"confirmation"/best,"medium")
    save(OUT/"qualification.json",dict(path=str(path),result=result))
    if result["passed"] and twenty_clean_wins(result["scores"]):
        path,result=qualification(path,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(path),result=result))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],sample_event=sample,output=OUT,modes=MODES,
               policy=player,phase_tag="keeper_cover",defensive_metrics=True)
    elif sys.argv[1:2]==["audit"]:
        audit()
    else:
        compare()
