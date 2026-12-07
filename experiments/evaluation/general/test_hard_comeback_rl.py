"""Use the RL defensive weights only while behind, then evaluate on new full hard fixtures."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

from collect_hard_defense_rl import BASE, OUT
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from hard_defense_rl import SYSTEM

STUDY=OUT/"comeback"
GROUPS={"first":list(range(18745,18765)),"second":list(range(18765,18785))}


def player(mode):
    if mode=="usual":return BASE
    folder=STUDY/"player";folder.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((BASE/"features.json").read_text())
    weights=(OUT/"adapter/sampler-checkpoint.txt").read_text().strip()
    cfg["passing_target_comparison"].update(hard_defense_rl=dict(while_trailing=True,sampler=weights),hard_defense_rl_system=SYSTEM)
    frozen_json(folder/"features.json",cfg)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (folder/name).exists():shutil.copyfile(BASE/name,folder/name)
        assert (folder/name).read_bytes()==(BASE/name).read_bytes()
    return folder


if __name__=="__main__":
    group,mode=sys.argv[1:];assert mode in ("usual","trained")
    STUDY.mkdir(exist_ok=True)
    frozen_json(STUDY/"design.json",dict(seeds=GROUPS,policy="Use the frozen epoch-two adapter on its defensive decision menu "
        "only when currently behind; resume the original player as soon as level. Each action still comes from Inkling. "
        "Selected retrospectively because its observed net scoring rate while trailing exceeded the baseline in both "
        "previous hard batches. Fix forty new hard seeds and compare both players on all of them. Use full-match goal "
        "difference, goals scored, goals allowed, clean wins and wins. Count exposure and recoveries from a deficit."))
    folder=STUDY/group/mode
    d=play(folder,"hard","usual",GROUPS[group],"frozen",None,None,None,player(mode))
    print(group,mode,{k:d[k] for k in ("wins","draws","losses","clean_wins","goals_for","goals_against")},flush=True)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(folder)],check=True)
