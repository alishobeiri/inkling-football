"""Test the incumbent and the matched-state first-touch prompt on new hard fixtures."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

from audit_first_hard_concessions import OUT
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from hard_first_touch import SYSTEM
from match_store import save
from test_hard_comeback_rl import STUDY

EVAL=OUT/"full-matches";SEEDS={"first":list(range(18785,18805)),"second":list(range(18805,18825))}


def player(mode):
    source=STUDY/"player"
    if mode=="usual":return source
    dest=EVAL/"players"/mode;dest.mkdir(parents=True,exist_ok=True)
    fs=json.loads((source/"features.json").read_text())
    cfg=json.loads((OUT/"first-touch-rollouts"/"policy.json").read_text())
    fs["passing_target_comparison"].update(hard_first_touch=cfg,hard_first_touch_system=SYSTEM)
    frozen_json(dest/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (dest/name).exists():shutil.copyfile(source/name,dest/name)
        assert (dest/name).read_bytes()==(source/name).read_bytes()
    return dest


if __name__=="__main__":
    group,mode=sys.argv[1:]
    assert group in SEEDS and mode in ("usual","touch")
    EVAL.mkdir(parents=True,exist_ok=True)
    frozen_json(EVAL/"design.json",dict(seeds=SEEDS,source=str(STUDY/"player"),method="Compare the frozen comeback player and "
        "a targeted first-touch menu on the same forty new hard seeds. Each player chooses every button. Primary "
        "endpoints: goals conceded, clean wins and goal difference. Record wins, scoring, how many decisions changed, "
        "and whether a home-half turnover preceded the first goal against. Do not promote a scoring tradeoff without "
        "quantifying it; compare the two groups separately as well as pooled."))
    folder=EVAL/group/mode
    d=play(folder,"hard","usual",SEEDS[group],"frozen",None,None,None,player(mode))
    print(group,mode,{k:d[k] for k in ("wins","draws","losses","clean_wins","goals_for","goals_against")},flush=True)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(folder)],check=True)
