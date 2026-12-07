"""Reserve unseen fixtures, play the common opponent baseline and select one player on development alone."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from hard_evals import CACHE,TRIALS,check,identity,play_block,read,reserve,signature
from manage_a_clean_lead_on_the_wing import OUT as WING
from match_store import save
from play_the_distinct_box_directions import OUT as BOX
from play_wing_support_and_box_defense_together import OUT as BOTH
from verify_the_distinct_direction_match_player import OUT as BOX_PLAYER,prepare


OUT=TRIALS/"wing-and-box-fresh-final-v1"
CANDIDATES={"box":BOX,"wing":WING,"both":BOTH}


def plan():
    prepare()
    # Let the normal reservation procedure exclude every prior match and all reserved future blocks.
    seeds=reserve(BOX_PLAYER)
    OUT.mkdir(exist_ok=True)
    details=dict(confirmation=seeds["confirmation"],reliability=seeds["reliability"],
        reservation=str(BOX_PLAYER/"design.json"),incumbent=identity(BOX_PLAYER/"players/current"),
        candidates={k:signature(p/"design.json") for k,p in CANDIDATES.items()},
        selection="Require each of the two paired full-time development groups to pass. Rank eligible "
        "players by their smaller group-level gain in clean-win rate, then pooled clean wins gained, "
        "goals conceded prevented, wins gained, goal difference gained, and finally fewer instructions. "
        "The common incumbent can play its prospective starts ahead of time. Select one challenger "
        "using development only. Compare it once on the same forty fresh starts, then test the two "
        "untouched reliability blocks only after prospective confirmation passes.")
    frozen_json(OUT/"design.json",details)
    return details


def batches(seeds):
    ordered=sum(seeds,[])
    return list(enumerate([ordered[i:i+5] for i in range(0,len(ordered),5)]))


def folder(phase,i,arm):
    return OUT/phase/f"batch-{i+1}"/arm


def controls(design):
    def one(job):
        i,block=job
        play_block(BOX_PLAYER/"players/current",folder("confirmation",i,"current"),block,CACHE)
        return len(block)
    with ThreadPoolExecutor(3) as pool:
        count=sum(pool.map(one,batches(design["confirmation"])))
    check(count==40,"Missing common baseline")
    save(OUT/"baseline-ready.json",dict(matches=count))
    print("Forty common baseline matches verified",flush=True)


def select():
    for p in CANDIDATES.values():
        while not (p/"decision.json").is_file():
            sleep(5)
    results={}
    for name,p in CANDIDATES.items():
        reports=[read(p/(g+"-scorecard.json")) for g in ("public","archived")]
        reports=[r.get("report",r) for r in reports]
        check([r["matches"] for r in reports]==[40,60],"Incomplete full-match development")
        if not all(r["passed"] for r in reports):
            results[name]=dict(eligible=False)
            continue
        deltas=[]
        for r in reports:
            a,b=r["totals"]["current"],r["totals"]["challenger"]
            deltas.append({k:b[k]-a[k] for k in ("wins","clean_wins","goals_for","goals_against")})
        def total(k):
            return sum(d[k] for d in deltas)
        rank=[min(d["clean_wins"]/r["matches"] for r,d in zip(reports,deltas,strict=True)),
              total("clean_wins"),-total("goals_against"),total("wins"),total("goals_for")-total("goals_against"),
              int(name!="both")]
        results[name]=dict(eligible=True,rank=rank,changes=deltas)
    eligible=[k for k,v in results.items() if v["eligible"]]
    winner=max(eligible,key=lambda k:results[k]["rank"]) if eligible else None
    frozen_json(OUT/"selection.json",dict(selected=winner,candidates=results))
    print("Selected using development",winner,flush=True)


if __name__=="__main__":
    design=plan()
    if sys.argv[1:]==["--baseline"]:
        controls(design)
    elif sys.argv[1:]==["--select"]:
        select()
    else:
        raise SystemExit("Expected --baseline or --select")
