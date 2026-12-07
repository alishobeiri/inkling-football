"""Preserve the football buttons and compare corrected descriptions on full medium fixtures."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_regain_matches import BASE
from match_store import load_match,save
from measure_pass_retention import OUT as PARENT
from pending_pass_description import SYSTEM
from player_context import messages_at

OUT=PARENT/"corrected-pass-description-matches"
SEEDS={"development":list(range(17305,17325)),"confirmation":list(range(17325,17345))}
SEEDS["lob-development"]=SEEDS["development"]
SEEDS["lob-confirmation"]=SEEDS["confirmation"]


def verify_one(path):
    from verify_pass_review_matches import check
    rec=check(path);assert rec["verified_decisions"]==rec["frames"]==3001
    return rec


def count_prompts(path):
    g=load_match(path);rows=g["decisions"]
    # Read the first chooser call as well as replies later reconsidered by pass_review.
    count=0
    for i,row in enumerate(rows):
        g["decisions"][i]={k:v for k,v in row.items() if k in ("state","frame")}
        try:
            if row["state"]["possession"]==[0,row["state"]["active"]] and row["state"]["ball"][0]<0:
                count+=messages_at(g,i)[0]["content"]==SYSTEM
        finally:g["decisions"][i]=row
    return count


def run(stage):
    narrow=stage.startswith("lob-")
    if stage.endswith("confirmation"):assert json.loads((OUT/(stage.replace("confirmation","development")+".json")).read_text())["passed"]
    OUT.mkdir(exist_ok=True)
    if narrow:
        frozen_json(OUT/"lob-only-design.json",dict(seeds={s:v for s,v in SEEDS.items() if s.startswith("lob-")},method="Restrict the corrected description to already requested lobs. Reuse the identical incumbent games from the broad development comparison. This is an exploratory narrowing on known fixtures. Apply the same performance gate and repeat on 20 previously unused confirmation seeds only if it passes."))
    else:
        frozen_json(OUT/"design.json",dict(seeds={s:v for s,v in SEEDS.items() if not s.startswith("lob-")},method="Factual correction only. Compare the same two legal pass buttons, in the same order, with the same player and opponent on 20 previously unused full matches. When the original pass menu reappears during a visible pending kick, replace speculative distance and recipient descriptions with the original request, age, current heading and pressure on the passer. Check each native frame and every hosted choice. Carry into a second set of fresh fixtures only for a strict clean-win or goals-against improvement with no worse wins, clean wins or concessions and at least 90 percent of original scoring."))
    player=OUT/("lob-only-player" if narrow else "player");player.mkdir(exist_ok=True)
    features=json.loads((BASE/"features.json").read_text());features["pass_length"]["pending_contact_system"]=SYSTEM
    if narrow:features["pass_length"]["pending_lob_only"]=True
    frozen_json(player/"features.json",features)
    for n in ("tactics.txt","sampler-checkpoint.txt"):
        if not (player/n).exists():shutil.copyfile(BASE/n,player/n)
        assert (player/n).read_bytes()==(BASE/n).read_bytes()
    root=OUT/stage/"medium"
    if narrow:
        root.mkdir(parents=True,exist_ok=True)
        incumbent=OUT/stage.removeprefix("lob-")/"medium"/"usual"
        if incumbent.is_dir() and not (root/"usual").exists():(root/"usual").symlink_to(incumbent,target_is_directory=True)
    def evaluate(arm,policy):
        folder=root/arm
        if (folder/"summary.json").exists():return json.loads((folder/"summary.json").read_text())
        return play(folder,"medium","usual",SEEDS[stage],"unused_frozen_comparison",None,None,None,policy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(evaluate,m,p) for m,p in (("usual",BASE),("corrected",player))}
        scores={m:j.result() for m,j in jobs.items()}
    changes=first_changes(root/"usual",root/"corrected",SEEDS[stage])
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",stage],check=True)
    a,b=scores["corrected"],scores["usual"]
    passed=(bool(changes) and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
        and a["goals_against"]<=b["goals_against"] and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"])
        and 10*a["goals_for"]>=9*b["goals_for"])
    save(OUT/(stage+".json"),dict(scores=scores,changes=changes,passed=passed))
    print(stage,passed,{m:[r[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,r in scores.items()},flush=True)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        stage=sys.argv[2]
        for arm in ("usual","corrected"):
            folder=OUT/stage/"medium"/arm
            shared=folder.resolve().parents[1]/(arm+"-verified.json")
            if folder.is_symlink() and shared.is_file():
                checks=json.loads(shared.read_text())
                assert len(checks)==len(SEEDS[stage]) and all(r["verified_decisions"]==3001 for r in checks)
                dest=OUT/stage/(arm+"-verified.json")
                if not dest.exists():dest.symlink_to(shared)
                continue
            paths=[folder/f"match-{s}.json" for s in SEEDS[stage]]
            with ProcessPoolExecutor(max_workers=3) as pool:
                results=list(pool.map(verify_one,paths))
                if arm=="corrected":save(OUT/stage/"prompt-counts.json",list(pool.map(count_prompts,paths)))
            save(OUT/stage/(arm+"-verified.json"),results)
    else:run(sys.argv[1])
