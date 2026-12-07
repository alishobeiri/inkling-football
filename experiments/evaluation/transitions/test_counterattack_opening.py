"""Compare the baseline with Inkling reading the first passing lanes on a counterattack."""
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import shutil
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from compare_regain_first_headings import player as reference, run
import compare_space_before_pass as replay
from counterattack_opening import READ_SYSTEM, SYSTEM, choice
from evaluate_inkling import DecisionCache
from fit_counterattack_actions import OUT as STUDY, RECEIVER, splits
from match_store import save
from test_cover_behind_keeper import archives
from test_first_time_regain_outlet import OUT as PRIOR

MODE=sys.argv[-1] if sys.argv[-1] in ("read","ranked","danger_read") else "read"
OUT=STUDY/MODE
START={"read":18385,"ranked":18425,"danger_read":18465}[MODE]
SEEDS={"development":list(range(START,START+20)),"confirmation":list(range(START+20,START+40))}


@lru_cache(maxsize=1)
def config():
    if MODE=="read":
        return dict(mode="read",receiver=RECEIVER)
    if MODE=="danger_read":
        assert json.loads((STUDY/"danger/test.json").read_text())["passed"]
        return dict(mode="read",receiver=RECEIVER,danger=json.loads((STUDY/"danger/model.json").read_text()))
    assert json.loads((STUDY/"test.json").read_text())["passed"]
    return json.loads((STUDY/"model.json").read_text())


@lru_cache(maxsize=2)
def player(mode):
    base=reference("space")
    if mode=="usual":
        return base
    target=OUT/"player";target.mkdir(parents=True,exist_ok=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(counterattack=config(),counterattack_system=SYSTEM if MODE=="ranked" else READ_SYSTEM)
    frozen_json(target/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (target/name).is_file():
            shutil.copyfile(base/name,target/name)
        assert (target/name).read_bytes()==(base/name).read_bytes()
    return target


def sample(rows,seed):
    times=[i for i,r in enumerate(rows[:-300]) if not r.get("target_comparison") and choice(rows,i,r["reply"],config())]
    return Random(seed+3496).choice(times) if times else None


def known(rows,seed):
    goals=json.loads((PRIOR/"attacking-turnover-counters.json").read_text())["goals"]
    t=next(r["start"] for r in goals if r["seed"]==seed)
    if t<len(rows)-200 and not rows[t].get("target_comparison") and choice(rows,t,rows[t]["reply"],config()):
        return t


def summarize(cases):
    report={}
    for mode in ("usual",MODE):
        arms=[c["arms"][mode] for c in cases]
        report[mode]=dict(n=len(arms),changed=sum(a["buttons"][0]!=c["arms"]["usual"]["buttons"][0] for c,a in zip(cases,arms)),
            regains=sum(a["regain_before_restart"] is not None and a["regain_before_restart"]<=50 for a in arms),
            forward_passes=sum(a["first_receiver_4s"] is not None and a["first_receiver_4s"][1]>=3 for a in arms),
            advance_m=round(sum(a["peak_opponent_progress_4s"] for a in arms),2),
            goals_15s=[sum(a["goals_15s"][k] for a in arms) for k in (0,1)],
            goals=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    return report


def main():
    from dotenv import load_dotenv
    ps=splits()["hosted"]
    player(MODE)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,sources=list(map(str,ps)),method=
        "First live opponent control after an attacking-half turnover. Compare a one-decision menu with the "
        "unchanged hosted player. One event per eligible game from sixty fixtures outside the offline train, "
        "validation and test splits. Both policies continue controlling every button. Separately replay nine "
        "previously traced counterattack goals for mechanism only. Determine promotion only from the sixty-game "
        "sample: four changed opening actions, no extra 30-second goals against and at least two more five-second "
        "regains, two fewer first forward passes, or a 10% drop in aggregate four-second opposition progress. "
        "Full matches need no fewer wins or clean wins, no more conceded, at least 90% of goals scored and "
        "strictly more clean wins or fewer concessions on paired development and confirmation seeds. "
        "Official medium requires 20 clean wins before hard."))
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
    known_seeds={r["seed"] for r in json.loads((PRIOR/"attacking-turnover-counters.json").read_text())["goals"]}
    try:
        for group,paths in (("known",[p for p in archives() if int(p.stem[6:]) in known_seeds]),("hosted",ps)):
            # Encode the variant in the child process argument used by the shared runner.
            cases=collect(paths,f"{group}-{MODE}",cache,OUT,__file__)
            report=summarize(cases)
            save(OUT/(group+".json"),report)
            print(group,report,flush=True)
    finally:
        cache.db.close()
    a,b=report[MODE],report["usual"]
    if (a["changed"]<4 or a["goals"][1]>b["goals"][1] or not (a["regains"]>=b["regains"]+2 or
            a["forward_passes"]<=b["forward_passes"]-2 or a["advance_m"]<.90*b["advance_m"])):
        return
    for stage in SEEDS:
        if not run(stage,("usual",MODE),OUT,SEEDS,player):
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path,score=qualification(OUT/"confirmation"/MODE,"medium")
    save(OUT/"qualification.json",dict(path=str(path),result=score))
    if score["passed"] and twenty_clean_wins(score["scores"]):
        path,score=qualification(path,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(path),result=score))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        group,MODE=sys.argv[3].split("-")
        OUT=STUDY/MODE
        replay.HORIZON=200 if group=="known" else 300
        replay.engine(Path(sys.argv[2]),sys.argv[3],sample_event=known if group=="known" else sample,
            output=OUT,modes=("usual",MODE),policy=player,phase_tag="counterattack",defensive_metrics=True,counter_metrics=True)
    else:
        main()
