"""Can Inkling use comparative receiver context to win full medium matches cleanly?"""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_pending_pass_matches import verify_one
from compare_regain_matches import BASE
from match_store import load_match,save
from passing_target_comparison import SYSTEM
from replay_passing_targets import OUT as RANKING

OUT=RANKING/"full-matches"
SEEDS={"development":list(range(17345,17365)),"confirmation":list(range(17365,17385))}


def prepare(geometry_only=False):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="Fresh full-match test with matched seeds. The two receiver cards present identical one-token options in alternating order. Both give the pass type, relative movement, lane clearance and projected marker distance; one also states the learned relative likelihood of named first control and retention. Show the learned description only if its held-out matched ranking beats both the nearest and most open teammate with a positive lower paired match-cluster confidence bound. The model can keep its normal action, select a direction, and recheck the lane before kicking. Compare clean wins, goals against, goals for and wins. Advance the best candidate with no fewer wins or clean wins, no extra conceded, at least 90% of incumbent scoring, and a strict clean-win or concession improvement. Require a repeat on new seeds before official medium qualification."))
    show_rank=not geometry_only and json.loads((RANKING/"held-out-ranking.json").read_text())["passed"]
    arms=["facts"]+(["ranked"] if show_rank else [])
    configs={"usual":BASE}
    for arm in arms:
        folder=OUT/"players"/arm;folder.mkdir(parents=True,exist_ok=True)
        f=json.loads((BASE/"features.json").read_text())
        cfg=json.loads((RANKING/"frozen-ranking.json").read_text())
        f["passing_target_comparison"]=dict(cfg,system=SYSTEM,show_rank=arm=="ranked")
        frozen_json(folder/"features.json",f)
        for n in ("tactics.txt","sampler-checkpoint.txt"):
            if not (folder/n).exists():shutil.copyfile(BASE/n,folder/n)
            assert (folder/n).read_bytes()==(BASE/n).read_bytes()
        configs[arm]=folder
    return configs


def evaluate(stage,geometry_only=False):
    configs=prepare(geometry_only)
    if stage=="confirmation":
        chosen=json.loads((OUT/"development.json").read_text())["selected"]
        assert chosen;configs={k:v for k,v in configs.items() if k in ("usual",chosen)}
    root=OUT/stage/"medium"
    def one(arm,policy):
        dest=root/arm
        if (dest/"summary.json").exists():return json.loads((dest/"summary.json").read_text())
        return play(dest,"medium","usual",SEEDS[stage],"unused_frozen_comparison",None,None,None,policy)
    with ThreadPoolExecutor(max_workers=len(configs)) as pool:
        jobs={m:pool.submit(one,m,p) for m,p in configs.items()};scores={m:j.result() for m,j in jobs.items()}
    if geometry_only:return
    candidates=[];differences={};usage={}
    for m in configs:
        if m=="usual":continue
        differences[m]=first_changes(root/"usual",root/m,SEEDS[stage])
        openings=0;turns=0;follows=0
        for seed in SEEDS[stage]:
            rows=load_match(root/m/f"match-{seed}.json")["decisions"]
            for r in rows:
                tag=r.get("target_comparison",{})
                if "options" in tag:
                    openings+=1;turns+=int(r["reply"] in tag["options"])
                follows+=int("follows" in tag)
        usage[m]=dict(openings=openings,chosen_turns=turns,followups=follows)
        a,b=scores[m],scores["usual"]
        if (differences[m] and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
            and a["goals_against"]<=b["goals_against"] and 10*a["goals_for"]>=9*b["goals_for"]
            and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"])):
            candidates.append((a["clean_wins"],-a["goals_against"],a["goals_for"],m))
    selected=max(candidates)[-1] if candidates else None
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",stage,*configs],check=True)
    save(OUT/(stage+".json"),dict(scores=scores,usage=usage,changes=differences,selected=selected))
    print(stage,selected,{m: [z[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,z in scores.items()},usage,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        for m in sys.argv[3:]:
            stage=sys.argv[2];root=OUT/stage
            with ProcessPoolExecutor(max_workers=3) as pool:
                checked=list(pool.map(verify_one,[root/"medium"/m/f"match-{s}.json" for s in SEEDS[stage]]))
            save(root/(m+"-verified.json"),checked)
    elif sys.argv[1]=="confirmation-control":
        dest=OUT/"confirmation/medium/usual"
        if not (dest/"summary.json").exists():
            play(dest,"medium","usual",SEEDS["confirmation"],"unused_frozen_comparison",None,None,None,BASE)
    elif sys.argv[1]=="preplay":evaluate("development",geometry_only=True)
    else:evaluate(sys.argv[1])
