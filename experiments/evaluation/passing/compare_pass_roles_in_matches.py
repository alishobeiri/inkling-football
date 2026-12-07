"""Compare the same passing menu with receiver location only or with location and role."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_passing_target_matches import OUT as PLAYERS
from compare_pending_pass_matches import verify_one
from match_store import save
from paired_pass_returns import OUT as PARENT

OUT=PARENT/"player-and-place"
BASE=PLAYERS/"players/ranked"
SEEDS={"development":list(range(17465,17485)),"confirmation":list(range(17485,17505))}


def prepare():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"match-design.json",dict(seeds=SEEDS,rule="On the same 20 new full medium matches, compare the incumbent short-pass menu with adding the current passer zone and projected receiver zone, then adding the passer and receiver roles to that same wording. Keep every button and the learned short-pass comparison fixed. Advance a changed policy only for strictly more clean wins or fewer conceded goals, no fewer wins or clean wins, no extra goals against and at least 90 percent of incumbent scoring. Confirm on a further 20 new games before new official qualification."))
    result={"usual":BASE}
    for mode in ("location","roles"):
        p=OUT/"players"/mode;p.mkdir(parents=True,exist_ok=True)
        features=json.loads((BASE/"features.json").read_text())
        features["passing_target_comparison"]["show_places"]=mode
        frozen_json(p/"features.json",features)
        for filename in ("tactics.txt","sampler-checkpoint.txt"):
            if not (p/filename).exists():shutil.copyfile(BASE/filename,p/filename)
            assert (p/filename).read_bytes()==(BASE/filename).read_bytes()
        result[mode]=p
    return result


def run(stage):
    players=prepare();seeds=SEEDS[stage];root=OUT/stage
    if stage=="confirmation":
        chosen=json.loads((OUT/"development.json").read_text())["selected"]
        if not chosen:raise ValueError("No passing prompt qualified for confirmation")
        players={k:v for k,v in players.items() if k in ("usual",chosen)}
    def one(item):
        mode,source=item;folder=root/mode
        if (folder/"summary.json").exists():return json.loads((folder/"summary.json").read_text())
        return play(folder,"medium","usual",seeds,"frozen_comparison",None,None,None,source)
    with ThreadPoolExecutor(max_workers=len(players)) as pool:
        scores=dict(zip(players,pool.map(one,players.items()),strict=True))
    changes={mode:first_changes(root/"usual",root/mode,seeds) for mode in players if mode!="usual"}
    if stage=="development":
        changes["location_to_roles"]=first_changes(root/"location",root/"roles",seeds)
    b=scores["usual"];candidates=[]
    for k,a in scores.items():
        if (k!="usual" and changes[k] and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
            and a["goals_against"]<=b["goals_against"] and 10*a["goals_for"]>=9*b["goals_for"]
            and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"])):
            candidates.append((a["clean_wins"],-a["goals_against"],a["goals_for"],k))
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",stage,*players],check=True)
    save(OUT/(stage+".json"),dict(scores=scores,changes=changes,selected=max(candidates)[-1] if candidates else None))
    print(stage,{k:tuple(s[f] for f in ("wins","clean_wins","goals_for","goals_against")) for k,s in scores.items()},flush=True)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        stage=sys.argv[2]
        for k in sys.argv[3:]:
            paths=[OUT/stage/k/f"match-{s}.json" for s in SEEDS[stage]]
            with ProcessPoolExecutor(max_workers=3) as pool:checks=list(pool.map(verify_one,paths))
            save(OUT/stage/(k+"-verified.json"),checks)
    else:run(sys.argv[1])
