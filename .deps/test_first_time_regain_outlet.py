"""Compare giving Inkling the same short outlet before or just after taking possession."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import shutil
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_regain_first_headings import run,player as reference
from compare_space_before_pass import engine
from evaluate_inkling import DecisionCache
from first_time_regain_outlet import SYSTEM,choice
from match_store import save
from probe_when_regain_can_change import OUT as STUDY
from test_cover_behind_keeper import archives

OUT=STUDY/"first-time-outlet"
SEEDS={"development":list(range(18245,18265)),"confirmation":list(range(18265,18285))}
MODES=("usual","early","late")


def player(mode):
    base=reference("space")
    if mode=="usual":
        return base
    dest=OUT/"players"/mode
    dest.mkdir(exist_ok=True,parents=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(regain_outlet_timing=mode,regain_outlet_timing_system=SYSTEM)
    frozen_json(dest/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (dest/name).exists():
            shutil.copyfile(base/name,dest/name)
        assert (base/name).read_bytes()==(dest/name).read_bytes()
    return dest


def sample(rows,seed):
    eligible=[]
    for i,r in enumerate(rows[:-300]):
        if r.get("target_comparison") or (eligible and i-eligible[-1]<25):
            continue
        if choice(rows,i,r["reply"],"early"):
            eligible.append(i)
    return Random(61249+seed).choice(eligible) if eligible else None


def main():
    from dotenv import load_dotenv
    paths=list(archives())[80:120]
    assert len({p.stem for p in paths})==40
    for mode in MODES:
        player(mode)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,archives=list(map(str,paths)),method=
        "Forty independent medium fixtures. Sample one approach to an opponent's ball per match using only "
        "the available history, own momentum, a reachable projected ball and a visible onside outfield outlet "
        "on the already-held heading. Compare the incumbent, offering a first-time pass before possession, and "
        "waiting for the same defender to obtain actual possession before offering a still-open outlet. Inkling "
        "chooses every button; the estimated receiver can change. Measure team-controlled ticks for two seconds "
        "before any restart, native physical pass contacts and actual recipients, and goals through thirty seconds. "
        "Take an arm to 20 fresh full matches if at least four cases change a button within the opening second. "
        "Require more clean wins or fewer concessions, no loss of wins or clean wins, no extra concessions, "
        "and 90 percent of baseline goals scored. Confirm on 20 more medium seeds before official qualification. "
        "Only 20 official medium clean wins permit hard.",system=SYSTEM))
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        records=collect(paths,"branches",cache,OUT,__file__)
    finally:
        cache.db.close()
    result={}
    for mode in MODES:
        arms=[r["arms"][mode] for r in records]
        result[mode]=dict(n=len(arms),
            changed_in_first_second=sum(r["arms"]["usual"]["buttons"][:10]!=a["buttons"][:10] for r,a in zip(records,arms)),
            requested_at_opening=sum(a["buttons"][0]=="p" for a in arms),
            control_ticks_2s=[sum(a["controlled_ticks_2s"][k] for a in arms) for k in (0,1)],
            goals_15s=[sum(a["goals_15s"][k] for a in arms) for k in (0,1)],
            goals_30s=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    save(OUT/"branches.json",result)
    print("approaches",result,flush=True)
    selected=["usual",*[m for m in MODES[1:] if result[m]["changed_in_first_second"]>=4]]
    if len(selected)==1:
        return
    for stage in SEEDS:
        best=run(stage,selected,OUT,SEEDS,player)
        if not best:
            return
        selected=["usual",best]
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path,score=qualification(OUT/"confirmation"/best,"medium")
    save(OUT/"qualification.json",dict(path=str(path),result=score))
    if score["passed"] and twenty_clean_wins(score["scores"]):
        path,score=qualification(path,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(path),result=score))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],sample_event=sample,output=OUT,modes=MODES,policy=player,
               phase_tag="regain_outlet_timing",delayed_modes=("late",),control_metrics=True,defensive_metrics=True)
    else:
        main()
