"""Test whether the nearest outfielder can take the ball before the keeper has to come out."""
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean
import json
import shutil
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from compare_regain_first_headings import run
from compare_space_before_pass import engine
from evaluate_inkling import DecisionCache
from loose_ball_keeper_cover import SYSTEM, choice
from match_store import save
from test_hosted_restart_switch import BASE, OUT as RESTART

OUT = RESTART / "keeper-cover" / "outfielder"
MODES = ("usual", "meet")
SEEDS = {"development": list(range(18545,18565)), "confirmation":list(range(18565,18585))}


@lru_cache(maxsize=2)
def player(mode):
    base=BASE/"player"
    if mode=="usual":
        return base
    assert mode=="meet"
    path=OUT/"player"
    path.mkdir(exist_ok=True,parents=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(cover_loose_ball=True,cover_loose_ball_system=SYSTEM)
    frozen_json(path/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (path/name).exists():
            shutil.copyfile(base/name,path/name)
        assert (path/name).read_bytes()==(base/name).read_bytes()
    return path


def sample(rows, seed):
    ticks=[]
    for i,r in enumerate(rows[:-300]):
        if r.get("target_comparison") or (ticks and i-ticks[-1]<30):
            continue
        if choice(rows,i,r["reply"]):
            ticks.append(i)
    return Random(seed+17238).choice(ticks) if ticks else None


def main():
    from dotenv import load_dotenv
    player("meet")
    sources=[p for stage in SEEDS for p in sorted((BASE/stage/"danger_read").glob("match-*.json"))]
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,sources=list(map(str,sources)),system=SYSTEM,method=
        "On one outcome-blind sampled opening per medium match, replay the same loose low ball with a keeper "
        "already advancing. Only offer the cue to the controlled outfielder predicted to reach the ball. "
        "Inkling chooses every button. Record the actual first owner, whether that named defender controls "
        "it, goalkeeper depth until recovery or stoppage over two seconds, and goals in thirty seconds. "
        "Advance to paired fresh medium matches for at least four changed openings, more first receptions "
        "by the named outfielder, no more goals conceded, and no higher mean peak goalkeeper depth. "
        "Require replicated full-match improvement in clean wins or goals against before official medium."))
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(player("usual")/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases=collect(sources,"branches",cache,OUT,__file__)
    finally:
        cache.db.close()
    from match_store import load_match
    shirts={}
    for c in cases:
        path=next(p for p in sources if p.name==f"match-{c['seed']}.json")
        shirts[c["seed"]]=load_match(path)["decisions"][c["tick"]]["state"]["active"]
    report={}
    for m in MODES:
        arms=[c["arms"][m] for c in cases]
        report[m]=dict(starts=len(cases),changed=sum(a["buttons"][0]!=c["arms"]["usual"]["buttons"][0]
            for c,a in zip(cases,arms)), defender_first=sum(bool(a["next_owner"]) and
                a["next_owner"][1:]==[0,shirts[c["seed"]]] for c,a in zip(cases,arms)),
            keeper_first=sum(bool(a["next_owner"]) and a["next_owner"][1:]==[0,0] for a in arms),
            peak_keeper_m=round(mean(a["peak_keeper_depth"] for a in arms),3) if arms else None,
            goals=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    save(OUT/"branches.json",report)
    print(report,flush=True)
    old,new=report["usual"],report["meet"]
    if (new["changed"]<4 or new["defender_first"]<=old["defender_first"] or
            new["goals"][1]>old["goals"][1] or new["peak_keeper_m"]>old["peak_keeper_m"]):
        return
    for stage in SEEDS:
        if not run(stage,MODES,OUT,SEEDS,player):
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path,score=qualification(OUT/"confirmation/meet","medium")
    save(OUT/"qualification.json",dict(path=str(path),result=score))
    if score["passed"] and twenty_clean_wins(score["scores"]):
        path,score=qualification(path,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(path),result=score))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],sample_event=sample,output=OUT,modes=MODES,
               policy=player,phase_tag="cover_loose_ball",receipt_metrics=True,
               defensive_metrics=True,keeper_metrics=True)
    else:
        main()
