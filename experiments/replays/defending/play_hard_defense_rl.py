"""Compare the frozen hard player, identical untrained menu and trained defensive specialist."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil
import sys

from collect_hard_defense_rl import BASE, FRESH,OUT
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_pending_pass_matches import verify_one
from hard_defense_rl import SYSTEM
from match_store import save


def player(mode):
    if mode=="usual":return BASE
    dest=OUT/"players"/mode;dest.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((BASE/"features.json").read_text())
    routing={"enabled":True}
    if mode=="trained":
        routing["sampler"]=(OUT/"adapter/sampler-checkpoint.txt").read_text().strip()
    elif mode!="menu":raise ValueError(mode)
    cfg["passing_target_comparison"].update(hard_defense_rl=routing,hard_defense_rl_system=SYSTEM)
    frozen_json(dest/"features.json",cfg)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/name).exists():shutil.copyfile(BASE/name,dest/name)
        assert (dest/name).read_bytes()==(BASE/name).read_bytes()
    return dest


if __name__=="__main__":
    if sys.argv[1]=="--verify":
        folder=Path(sys.argv[2]); files=sorted(folder.glob("match-*.json"))
        assert len(files)==20
        with ProcessPoolExecutor(max_workers=3) as pool:r=list(pool.map(verify_one,files))
        assert sum(v["verified_decisions"] for v in r)==60020
        save(folder/"verified-decisions.json",r)
        print("Verified",len(r),sum(v["verified_decisions"] for v in r),flush=True)
    else:
        import subprocess
        mode=sys.argv[1]
        stage=sys.argv[2] if len(sys.argv)>2 else "fresh"
        seeds={"fresh":FRESH,"confirmation":list(range(18725,18745))}[stage]
        folder=OUT/stage/mode
        if stage=="confirmation":
            frozen_json(OUT/"confirmation-design.json",dict(seeds=seeds,method="After the same untrained menu won the first twenty hard fixtures, replicate the comparison on twenty different seeds while the first reinforcement-learning adapter is still training."))
        summary=play(folder,"hard","usual",seeds,"frozen",None,None,None,player(mode))
        print(mode,{k:summary[k] for k in ("wins","draws","losses","goals_for","goals_against","clean_wins")},flush=True)
        subprocess.run([str(ROOT/".football/bin/python"),__file__,"--verify",str(folder)],check=True)
