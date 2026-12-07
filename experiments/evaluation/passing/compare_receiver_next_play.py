"""Test whether visible onward support and goal-line danger improve the already ranked comparison."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_pending_pass_matches import verify_one
from compare_passing_target_matches import OUT as BASELINE,SEEDS,prepare
from compare_regain_matches import BASE
from match_store import save

OUT=BASELINE/"onward-support"
REPLICATION=list(range(17385,17405))


def better(a,b):
    return (a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"]
          and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]) and 10*a["goals_for"]>=9*b["goals_for"])


def run():
    root=OUT/"development";player=OUT/"player";player.mkdir(parents=True,exist_ok=True)
    ranked=prepare()["ranked"]
    frozen_json(OUT/"design.json",dict(seeds=SEEDS["confirmation"],method="On 20 new seeds compare the unchanged learned receiver ranking to the same choices with the receiver's current forward support, or a warning when an overhit pass would run between our own posts. These seeds are reserved for the original prompt's independent confirmation. Run this extra arm prospectively and compare to both original arms after all final scores have been verified."))
    fs=json.loads((ranked/"features.json").read_text());fs["passing_target_comparison"]["next_play"]=True
    frozen_json(player/"features.json",fs)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (player/n).exists():shutil.copyfile(ranked/n,player/n)
        assert (player/n).read_bytes()==(ranked/n).read_bytes()
    dst=root/"medium"/"next"
    if not (dst/"summary.json").exists():play(dst,"medium","usual",SEEDS["confirmation"],"unused_frozen_comparison",None,None,None,player)
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify"],check=True)


def compare():
    root=OUT/"development";ref=BASELINE/"confirmation";seeds=SEEDS["confirmation"]
    for folder,arm in ((root,"next"),(ref,"ranked"),(ref,"usual")):
        assert len(json.loads((folder/(arm+"-verified.json")).read_text()))==20
    scores={m:json.loads((p/"medium"/m/"summary.json").read_text()) for m,p in (("next",root),("ranked",ref),("usual",ref))}
    changes=first_changes(ref/"medium/ranked",root/"medium/next",seeds)
    passed=bool(changes) and all(better(scores["next"],scores[m]) for m in ("usual","ranked"))
    save(OUT/"development.json",dict(scores=scores,changes=changes,passed=passed))
    print("onward support",passed,{m:[r[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,r in scores.items()})


def repeat():
    assert json.loads((OUT/"development.json").read_text())["passed"]
    frozen_json(OUT/"replication-design.json",dict(seeds=REPLICATION,method="Compare the frozen onward-support player to the incumbent on a further twenty unused full medium games. Require the same clean-win or goals-against gain, no fewer wins, and at least 90 percent of incumbent scoring. Verify every action before advancing to the official medium gate."))
    root=OUT/"confirmation"
    def one(m,policy):
        dest=root/"medium"/m
        if (dest/"summary.json").exists():return json.loads((dest/"summary.json").read_text())
        return play(dest,"medium","usual",REPLICATION,"unused_frozen_comparison",None,None,None,policy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(one,m,p) for m,p in (("usual",BASE),("next",OUT/"player"))}
        scores={m:j.result() for m,j in jobs.items()}
    changes=first_changes(root/"medium/usual",root/"medium/next",REPLICATION)
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify","repeat"],check=True)
    passed=bool(changes) and better(scores["next"],scores["usual"])
    save(OUT/"confirmation.json",dict(scores=scores,passed=passed,changes=changes))
    print("replication",passed,{m:[r[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,r in scores.items()},flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["verify"]:
        repeat_run=sys.argv[2:3]==["repeat"];root=OUT/("confirmation" if repeat_run else "development")
        seeds=REPLICATION if repeat_run else SEEDS["confirmation"]
        for arm in (("usual","next") if repeat_run else ("next",)):
            with ProcessPoolExecutor(max_workers=3) as pool:
                checks=list(pool.map(verify_one,[root/"medium"/arm/f"match-{s}.json" for s in seeds]))
            save(root/(arm+"-verified.json"),checks)
    elif sys.argv[1:2]==["compare"]:compare()
    elif sys.argv[1:2]==["repeat"]:repeat()
    else:run()
