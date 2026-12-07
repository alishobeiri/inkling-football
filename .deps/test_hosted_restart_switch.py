"""Let the same hosted player decide whether to aim and switch after a long free kick."""
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import shutil
import sys

from branch_return_run import collect
from calibrate_restart_switch_flight import OUT
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_numeric_pass_roles import qualifies
from compare_regain_first_headings import player as incumbent,run
import compare_space_before_pass as replay
from evaluate_inkling import DecisionCache
from fit_counterattack_actions import OUT as PARENT
from match_store import save
from restart_switch_choice import choice,SYSTEM

BASE=PARENT/"danger_read"
MODES=("usual","wide","nearer")
SEEDS={"development":list(range(18505,18525)),"confirmation":list(range(18525,18545))}


@lru_cache(maxsize=4)
def player(mode):
    if mode=="official":
        return incumbent("space")
    source=BASE/"player"
    if mode=="usual":
        return source
    target=OUT/"players"/mode;target.mkdir(parents=True,exist_ok=True)
    fs=json.loads((source/"features.json").read_text())
    settings=dict(flight=json.loads((OUT/"flight-model.json").read_text()),only_better_route=mode=="nearer")
    fs["passing_target_comparison"].update(restart_switch=settings,restart_switch_system=SYSTEM)
    frozen_json(target/"features.json",fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (target/name).exists():
            shutil.copyfile(source/name,target/name)
        assert (source/name).read_bytes()==(target/name).read_bytes()
    return target


@lru_cache(maxsize=1)
def options():
    return json.loads((player("wide")/"features.json").read_text())["passing_target_comparison"]["restart_switch"]


def sample(rows,seed):
    matches=[i for i,r in enumerate(rows[:-300]) if not r.get("target_comparison") and choice(rows,i,r["reply"],options())]
    return Random(38111+seed).choice(matches) if matches else None


def known_events():
    events={}
    for stage in SEEDS:
        file=PARENT/"free-kick-audit"/f"danger_read-{stage}-danger_read.json"
        for r in json.loads(file.read_text())["events"]:
            if r["team"]==1 and r["action"]=="high pass":
                events[r["seed"]]=r["kick"]+1
    return events


def known(rows,seed):
    t=known_events()[seed]
    if t+replay.HORIZON<=len(rows) and not rows[t].get("target_comparison") and choice(rows,t,rows[t]["reply"],options()):
        return t


def summarize(cases):
    result={}
    for m in MODES:
        arms=[c["arms"][m] for c in cases]
        result[m]=dict(n=len(arms),changed=sum(a["buttons"][:2]!=c["arms"]["usual"]["buttons"][:2] for a,c in zip(arms,cases)),
            switched_02s=sum("w" in a["buttons"][:2] for a in arms),
            ours_first=sum(a["next_owner"] is not None and a["next_owner"][1]==0 for a in arms),
            theirs_first=sum(a["next_owner"] is not None and a["next_owner"][1]==1 for a in arms),
            regain_4s=sum(a["regain_before_restart"] is not None and a["regain_before_restart"]<=40 for a in arms),
            goals=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    return result


def main():
    from dotenv import load_dotenv
    sources=[p for stage in SEEDS for p in sorted((BASE/stage/"danger_read").glob("match-*.json"))]
    assert len(sources)==40 and len(set(p.name for p in sources))==40
    existing=known_events()
    for m in MODES:player(m)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,sources=list(map(str,sources)),system=SYSTEM,method=
        "The same high-risk counterattack player controls all buttons in each arm. Show a choice at the first live "
        "tick of an opposing deep free kick and a switch choice one tick later if the aiming direction was chosen "
        "and the same outfielder still controls. Compare the broad menu and one requiring a three-metre head start "
        "for another outfielder at the forecast reception. Separate four known historical goal origins from the "
        "random eligible restart per remaining game. Report actual first possession, four-second recoveries and "
        "30-second goal totals. Take the variant with at least three changed openings and the most first receptions "
        "into full matches, breaking ties by fewer goals against, then four-second regains and narrower applicability. "
        "Use fresh matched full medium matches against both the unchanged danger player and the official incumbent. "
        "Require no loss in wins or clean wins, no extra goals against, at least 90% of scoring, and a strict clean-win "
        "or goals-against gain against both on both independent stages. Official medium requires twenty clean wins "
        "before moving to hard."))
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(sources[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        for group,paths in (("known",[p for p in sources if int(p.stem[6:]) in existing]),
                            ("prospective",[p for p in sources if int(p.stem[6:]) not in existing])):
            cases=collect(paths,group,cache,OUT,__file__)
            report=summarize(cases)
            save(OUT/(group+".json"),report)
            print(group,report,flush=True)
    finally:
        cache.db.close()
    candidates=[m for m in MODES[1:] if report[m]["changed"]>=3]
    if not candidates:
        return
    selected=max(candidates,key=lambda m:(report[m]["ours_first"],-report[m]["goals"][1],report[m]["regain_4s"],m=="nearer"))
    for stage in SEEDS:
        run(stage,("usual",selected,"official"),OUT,SEEDS,player)
        data=json.loads((OUT/(stage+".json")).read_text());scores=data["scores"]
        passed=bool(data["changes"][selected]) and all(qualifies(scores[selected],scores[m]) for m in ("usual","official"))
        save(OUT/(stage+"-against-both.json"),dict(candidate=selected,passed=passed))
        if not passed:
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path,score=qualification(OUT/"confirmation"/selected,"medium")
    save(OUT/"qualification.json",dict(path=str(path),result=score))
    if score["passed"] and twenty_clean_wins(score["scores"]):
        path,score=qualification(path,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(path),result=score))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        group=sys.argv[3];replay.HORIZON=180 if group=="known" else 300
        replay.engine(Path(sys.argv[2]),group,sample_event=known if group=="known" else sample,output=OUT,modes=MODES,
            policy=player,phase_tag="restart_switch",receipt_metrics=True,defensive_metrics=True,optional_modes=("nearer",))
    else:
        main()
