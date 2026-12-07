"""Compare Inkling's first-touch carry on fresh paired full-length medium fixtures."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_regain_matches import BASE
from match_store import load_match,save
from test_carry_before_defensive_pass import OUT as SHORT
from wide_first_touch import SYSTEM

OUT=SHORT/"fresh-full-matches"
SEEDS={"development":list(range(17265,17285)),"confirmation":list(range(17285,17305))}


def verify(stage):
    from verify_pass_review_matches import check
    root=OUT/stage
    for arm in ("usual","carry"):
        paths=[root/"medium"/arm/f"match-{s}.json" for s in SEEDS[stage]]
        with ProcessPoolExecutor(max_workers=3) as pool:answers=list(pool.map(check,paths))
        assert all(r["verified_decisions"]==r["frames"]==3001 for r in answers)
        save(root/(arm+"-verified.json"),answers)


def run(stage):
    results=[json.loads((SHORT/(s+".json")).read_text())["counts"] for s in ("development","confirmation")]
    tot=lambda a,k:sum(r[a][k] for r in results)
    assert (tot("carry","changed")>=10 and tot("carry","goals_for")>=tot("usual","goals_for")
            and tot("carry","shots_against")<=tot("usual","shots_against")
            and tot("carry","goals_against")<=tot("usual","goals_against")
            and (tot("carry","shots_against")<tot("usual","shots_against") or tot("carry","goals_against")<tot("usual","goals_against")))
    if stage=="confirmation":assert json.loads((OUT/"development.json").read_text())["passed"]
    OUT.mkdir(exist_ok=True);player=OUT/"player";player.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="Use the identical hosted player, opponent and full match length in both arms. Inkling decides every button on a fresh batch of 20 medium fixtures. Verify stored actions against their actual hosted prompts and replay through the final whistle. Advance when the cue changes decisions, the candidate has at least as many wins and clean wins, no additional goals against, and at least 90 percent of original scoring. Require a strict gain in clean wins or reduction in goals against. Repeat on 20 new matches before official qualification."))
    frozen_json(player/"features.json",dict(json.loads((BASE/"features.json").read_text()),wide_first_touch=dict(system=SYSTEM)))
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (player/name).exists():shutil.copyfile(BASE/name,player/name)
        assert (player/name).read_bytes()==(BASE/name).read_bytes()
    root=OUT/stage/"medium"
    def evaluate(arm,policy):
        folder=root/arm
        if (folder/"summary.json").exists():return json.loads((folder/"summary.json").read_text())
        return play(folder,"medium","usual",SEEDS[stage],"unused_frozen_comparison",None,None,None,policy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={a:pool.submit(evaluate,a,p) for a,p in (("usual",BASE),("carry",player))}
        scores={a:f.result() for a,f in tasks.items()}
    changes=first_changes(root/"usual",root/"carry",SEEDS[stage])
    for c in changes:
        row=load_match(root/"carry"/f"match-{c['seed']}.json")["decisions"][c["tick"]]
        assert row["wide_carry"]["original"]==c["before"]
    a,b=scores["carry"],scores["usual"]
    passed=(bool(changes) and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
            and a["goals_against"]<=b["goals_against"] and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"])
            and 10*a["goals_for"]>=9*b["goals_for"])
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",stage],check=True)
    save(OUT/(stage+".json"),dict(scores=scores,passed=passed,changes=changes))
    print(stage,passed,[(m,s["wins"],s["clean_wins"],s["goals_for"],s["goals_against"]) for m,s in scores.items()],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="verify":verify(sys.argv[2])
    else:run(sys.argv[1])
