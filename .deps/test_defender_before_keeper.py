"""Test the outfield interception while the single-player goalkeeper still has cover."""
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
from random import Random
import shutil
from statistics import mean
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_regain_first_headings import player as reference,run
from compare_space_before_pass import engine
from defender_before_keeper import SYSTEM,choice,race
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from phase_controls import options
from test_cover_behind_keeper import OUT as COVER,archives

OUT=COVER.parent/"defender-before-keeper"
SEEDS={"development":list(range(18165,18185)),"confirmation":list(range(18185,18205))}
MODES=("usual","defender")
LANE=os.environ.get("KEEPER_SHOOTING_LANE")=="1"
if LANE:
    from protect_keeper_position import SYSTEM,choice
    OUT=OUT/"shooting-lane"
    SEEDS={"development":list(range(18205,18225)),"confirmation":list(range(18225,18245))}


@lru_cache(maxsize=1)
def switch_model():
    cfg=json.loads((reference("space")/"features.json").read_text())["reachable_handoff"]
    return {k:cfg[k] for k in ("path","sha256")}


def player(mode):
    base=reference("space")
    if mode=="usual":
        return base
    p=OUT/"player"
    p.mkdir(exist_ok=True,parents=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(defender_first=switch_model(),defender_first_system=SYSTEM)
    if LANE:
        fs["passing_target_comparison"]["defender_first_lane"]=True
    assert options(fs)==(False,True,False)
    frozen_json(p/"features.json",fs)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (p/n).exists():
            shutil.copyfile(base/n,p/n)
        assert (base/n).read_bytes()==(p/n).read_bytes()
    return p


def sample(rows,seed):
    spells=[]
    for i,r in enumerate(rows[:-300]):
        if r.get("target_comparison") or (spells and i-spells[-1]<25):
            continue
        if choice(rows,i,r["reply"],switch_model()):
            spells.append(i)
    return Random(seed+7131).choice(spells) if spells else None


def audit():
    coverage=json.loads((COVER/"concession-coverage.json").read_text())
    goals={(g["seed"],g["tick"]):g for g in coverage["goals"]}
    counts=Counter()
    for p in archives():
        g=load_match(p);rows=g["decisions"]
        assert not options(g["features"])[2]
        counts["games"]+=1
        counts["decisions"]+=len(rows)
        counts["rush_commands"]+=sum(r["reply"] in ("g","G") for r in rows)
        counts["rush_held_ticks"]+=sum("keeper_rush" in r["state"]["sticky"] for r in rows)
        for (seed,t),info in goals.items():
            if seed!=g["seed"]:
                continue
            start=t-1
            while start>max(0,t-50):
                z=rows[start-1]["state"]
                if z["score"]!=rows[t-1]["state"]["score"] or z["possession"][0]==0 or z["mode"]!="normal":
                    break
                start-=1
            frames=[i for i in range(start,t) if race(rows[i]["state"])]
            counts["goals_with_earlier_outfield_option"]+=bool(frames)
            if info["keeper_exposed_ticks"]:
                counts["exposed_with_earlier_option"]+=any(i<info["keeper_exposed_ticks"][0] for i in frames)
    save(OUT/"archive-audit.json",counts)
    print("audit",counts,flush=True)


def main():
    from dotenv import load_dotenv
    paths=list(archives())[100:140] if LANE else list(archives())[60:100]
    assert len(set(p.name for p in paths))==len(paths)==40
    player("defender")
    design=dict(seeds=SEEDS,system=SYSTEM,archives=list(map(str,paths)),method=
        "Select one open-play position per archived game without looking ahead. The keeper is within seven metres "
        "of the line, an outfielder can approach the attacker's projected next touch and has a two-metre head "
        "start over the keeper. Offer a direct interception to the closest outfielder or a switch if that shirt is "
        "independently predicted with at least 70% probability. Keep all native goalkeeper controls disabled for "
        "both players. Restore each state, test the normal player and the new context. Measure keeper maximum "
        "depth over the next two seconds until a score, regain or restart, recovery within five seconds, and goals "
        "through thirty seconds. Require at least four changed opening buttons for fresh full games. Advance a "
        "full-game arm for more clean wins or fewer conceded goals with no worse wins, clean wins, goals against, "
        "and at least 90 percent of incumbent scoring. Confirm on 20 more seeds before official qualification.")
    if LANE:
        design["method"]=("Select one position per game while the keeper is already moving upfield and a defender can "
            "reach the carried ball. Offer to protect the estimated shooting position used by the native keeper AI. "
            "Require an initial outfield option different from the incumbent. Use only information available before "
            "the decision. Compare the verified 30-second branches. Require four changed openings and at least two "
            "fewer keepers advancing a further three metres or fewer goals conceded; require no more goals conceded "
            "through thirty seconds and no fewer five-second regains. If qualified, compare twenty new full medium "
            "games on matched seeds, requiring improved clean wins or goals against, no decline in wins, clean wins "
            "or concessions and 90% of incumbent scoring. Replicate on another twenty before official medium. ")
    frozen_json(OUT/"design.json",design)
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases=collect(paths,"branches",cache,OUT,__file__)
    finally:
        cache.db.close()
    report={}
    for mode in MODES:
        arms=[c["arms"][mode] for c in cases]
        report[mode]=dict(n=len(cases),changed=sum(a["buttons"][0]!=c["arms"]["usual"]["buttons"][0] for a,c in zip(arms,cases)),
            peak_depth_m=round(mean(a["peak_keeper_depth"] for a in arms),3) if arms else None,
            advanced_3m=sum(a["peak_keeper_depth"]-a["initial_keeper_depth"]>=3 for a in arms),
            regained_5s=sum(a["regain_before_restart"] is not None and a["regain_before_restart"]<=50 for a in arms),
            goals_15s=[sum(a["goals_15s"][k] for a in arms) for k in (0,1)],
            goals_30s=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    save(OUT/"branches.json",report)
    print("branches",report,flush=True)
    if report["defender"]["changed"]<4:
        return
    if LANE:
        old,new=report["usual"],report["defender"]
        if (new["goals_30s"][1]>old["goals_30s"][1] or new["regained_5s"]<old["regained_5s"]
                or (new["advanced_3m"]>old["advanced_3m"]-2 and new["goals_30s"][1]==old["goals_30s"][1])):
            return
    for stage in SEEDS:
        if not run(stage,MODES,OUT,SEEDS,player):
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    p,result=qualification(OUT/"confirmation/defender","medium")
    save(OUT/"qualification.json",dict(path=str(p),result=result))
    if result["passed"] and twenty_clean_wins(result["scores"]):
        p,result=qualification(p,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(p),result=result))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],sample_event=sample,output=OUT,modes=MODES,policy=player,
               phase_tag="defender_first",defensive_metrics=True,keeper_metrics=True)
    elif sys.argv[1:2]==["audit"]:
        OUT.mkdir(exist_ok=True,parents=True)
        audit()
    else:
        main()
