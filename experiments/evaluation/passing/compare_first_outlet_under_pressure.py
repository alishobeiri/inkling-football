"""Evaluate Inkling's first pass versus taking a touch while closely challenged."""
from collections import Counter
from pathlib import Path
from random import Random
import json
import shutil
import sys

from branch_return_run import collect
from compare_box_receiver_handoffs import source_paths
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_regain_first_headings import OUT as BASE, player as reference, run
from compare_space_before_pass import engine
from evaluate_inkling import DecisionCache
from first_outlet_under_pressure import SYSTEM,opening
from match_store import load_match,save

OUT=BASE/"first-outlet-under-pressure"
MODES=("usual","turn","outlet")
SEEDS={"development":list(range(17965,17985)),"confirmation":list(range(17985,18005))}


def player(mode):
    base=reference("space")
    if mode=="usual":
        return base
    target=OUT/"players"/mode
    target.mkdir(parents=True,exist_ok=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(first_outlet=mode,first_outlet_system=SYSTEM)
    frozen_json(target/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (target/name).exists():
            shutil.copyfile(base/name,target/name)
        assert (target/name).read_bytes()==(base/name).read_bytes()
    return target


def sample(rows,seed):
    events=[]
    for i,r in enumerate(rows[:-300]):
        if r.get("target_comparison") or (events and i-events[-1]<20):
            continue
        if opening(rows,i,r["reply"],"turn"):
            events.append(i)
    return Random(17365+seed).choice(events) if events else None


def experiment():
    from dotenv import load_dotenv
    OUT.mkdir(parents=True,exist_ok=True)
    paths=source_paths()
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,system=SYSTEM,archives=list(map(str,paths)),method=
        "When a controlled outfielder first asks for a pass within the first three controlled ticks of an own-half "
        "regain and an opponent is within 1.5 m, offer the pass now or one escape touch. The outlet variant can "
        "turn toward an onside teammate if it retains comparable room and can offer a ground pass on the next "
        "tick if still controlled, aimed correctly, and the lane is still open. Keep prior tagged decisions intact. "
        "Select one eligible spell uniformly per archived medium game, independent of outcomes. Compare all three "
        "policies from the same engine state for 30 seconds, verifying native state hashes. Score immediate "
        "opponent control, subsequent goals, and decision changes. Advance each candidate that changes at least "
        "four opening buttons to paired full medium games. Require a strict gain in clean wins or fewer conceded "
        "goals without fewer wins or clean wins, extra goals against, or losing over 10 percent of scoring. "
        "Confirm on a further twenty seeds and attempt twenty official medium clean wins before hard."))
    for m in MODES:
        player(m)
    load_dotenv(ROOT/".env")
    cp=(paths[0].parent/"sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",cp)
    try:
        cases=collect(paths,"branches",cache,OUT,__file__)
    finally:
        cache.db.close()
    results={}
    for m in MODES:
        arms=[r["arms"][m] for r in cases]
        results[m]=dict(positions=len(cases),changed=sum(a["buttons"][0]!=r["arms"]["usual"]["buttons"][0]
            for a,r in zip(arms,cases)),opponent_first_2s=sum(a["end"][1]=="opponent" and a["end"][0]<=20 for a in arms),
            goals=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    save(OUT/"probe.json",results)
    print("Paired decisions",results,flush=True)
    modes=["usual",*[m for m in MODES[1:] if results[m]["changed"]>=4]]
    if len(modes)<2:
        return
    for stage in SEEDS:
        best=run(stage,modes,OUT,SEEDS,player)
        use={}
        for m in modes[1:]:
            counts=Counter()
            for p in (OUT/stage/m).glob("match-*.json"):
                for r in load_match(p)["decisions"]:
                    tag=r.get("target_comparison",{})
                    if phase:=tag.get("first_outlet"):
                        counts[phase]+=1
                        counts[phase+"_changed"]+=r["reply"]!=tag["original"]
                        counts["target_shown"]+=phase=="start" and "target" in tag
            use[m]=counts
        save(OUT/(stage+"-choices.json"),use)
        if best is None:
            return
        modes=["usual",best]
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    p,m=qualification(OUT/"confirmation"/best,"medium")
    save(OUT/"qualification.json",dict(path=str(p),result=m))
    if m["passed"] and twenty_clean_wins(m["scores"]):
        p,h=qualification(p,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(p),result=h))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,modes=MODES,policy=player,sample_event=sample,phase_tag="first_outlet")
    else:
        experiment()
