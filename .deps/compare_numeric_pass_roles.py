"""Test whether giving Inkling the fitted pass values improves full-match outcomes."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
from compare_dribble_pursuit import ROOT,play
from compare_clean_defenses import frozen_json
from compare_hard_archives import first_changes
from compare_pass_roles_in_matches import BASE,OUT as PARENT,SEEDS
from compare_pending_pass_matches import verify_one
from match_store import save

OUT=PARENT/"numeric-context"


def read_score(folder):
    return json.loads((folder/"summary.json").read_text())


def qualifies(a,b):
    return (a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and
        a["goals_against"]<=b["goals_against"] and 10*a["goals_for"]>=9*b["goals_for"] and
        (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))


def run(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="Reuse the same development fixtures and reference games. Display exactly the same roles, field zones, receiver cards and available buttons in both numeric arms. Add the estimated 30-second goal difference relative to the nearest short pass from the frozen location-only or role-and-location model. The models were trained before using these fresh seeds. Require a full-match gain in clean wins or goals conceded, no losses in wins or clean wins, no extra conceded goals, and at least 90% of reference goals scored, against both the incumbent and the role-text baseline. Repeat the best qualifying variant on a further twenty new medium seeds before official qualification."))
    chosen=["location","roles"] if stage=="development" else [json.loads((OUT/"development.json").read_text())["selected"]]
    assert all(chosen)
    players={};folders={}
    for m in chosen:
        source=OUT/"players"/m;source.mkdir(parents=True,exist_ok=True)
        cfg=json.loads((BASE/"features.json").read_text())
        model=json.loads((PARENT/(m+"-model.json")).read_text())
        cfg["passing_target_comparison"].update(show_places="roles",pass_value={k:model[k] for k in ("mode","weights")})
        frozen_json(source/"features.json",cfg)
        for n in ("tactics.txt","sampler-checkpoint.txt"):
            if not (source/n).is_file():shutil.copyfile(BASE/n,source/n)
            assert (source/n).read_bytes()==(BASE/n).read_bytes()
        players[m]=source;folders[m]=OUT/stage/m
    refs={"usual":BASE,"facts":PARENT/"players/roles"}
    if stage=="development":
        folders.update(usual=PARENT/stage/"usual",facts=PARENT/stage/"roles")
    else:
        players.update(refs);folders.update({k:OUT/stage/k for k in refs})
    def one(k):
        if not (folders[k]/"summary.json").is_file():
            play(folders[k],"medium","usual",SEEDS[stage],"frozen_comparison",None,None,None,players[k])
    with ThreadPoolExecutor(max_workers=len(players)) as pool:list(pool.map(one,players))
    scores={k:read_score(p) for k,p in folders.items()}
    changes={k:first_changes(folders["facts"],folders[k],SEEDS[stage]) for k in chosen}
    candidates=[k for k in chosen if changes[k] and all(qualifies(scores[k],scores[ref]) for ref in refs)]
    order=lambda k:(scores[k]["clean_wins"],-scores[k]["goals_against"],scores[k]["goals_for"])
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",stage,*players],check=True)
    save(OUT/(stage+".json"),dict(scores=scores,changes=changes,selected=max(candidates,key=order) if candidates else None))
    print(stage,{k:[s[k2] for k2 in ("wins","clean_wins","goals_for","goals_against")] for k,s in scores.items()},flush=True)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        stage=sys.argv[2]
        for k in sys.argv[3:]:
            paths=[OUT/stage/k/f"match-{s}.json" for s in SEEDS[stage]]
            with ProcessPoolExecutor(max_workers=3) as pool:out=list(pool.map(verify_one,paths))
            save(OUT/stage/(k+"-verified.json"),out)
    else:run(sys.argv[1])
