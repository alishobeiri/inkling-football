"""Replicate the first-touch prompt and test keeping momentum in exposed defensive situations."""
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from first_touch_danger import SYSTEM
from fit_first_touch_danger import OUT as MODEL
from test_hard_first_touch import OUT,player

STUDY=OUT/"independent-hard"
SEEDS=list(range(18825,18845))
MODES=("usual","touch","stride")


def prepare(mode):
    if mode in ("usual","touch"):return player(mode)
    assert mode=="stride"
    source=player("touch")
    dest=STUDY/"players"/mode;dest.mkdir(parents=True,exist_ok=True)
    assert json.loads((MODEL/"results.json").read_text())["passed"]
    cfg=json.loads((source/"features.json").read_text())
    cfg["passing_target_comparison"].update(first_touch_danger=json.loads((MODEL/"candidate.json").read_text()),
                                            first_touch_danger_system=SYSTEM)
    frozen_json(dest/"features.json",cfg)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/name).exists():shutil.copyfile(source/name,dest/name)
        assert (dest/name).read_bytes()==(source/name).read_bytes()
    return dest


if __name__=="__main__":
    mode=sys.argv[1];assert mode in MODES
    STUDY.mkdir(exist_ok=True)
    frozen_json(STUDY/"design.json",dict(seeds=SEEDS,modes=list(MODES),method="Twenty unused hard seeds. "
        "Compare the incumbent, the frozen first-touch menu from the prior forty-seed test, and that menu plus a second "
        "opportunity to keep the current stride when goal-side cover and ball geometry imply danger. Freeze all estimates "
        "before these fixtures. Compare conceded goals, clean wins and scoring independently. Every button comes from Inkling."))
    path=STUDY/mode
    result=play(path,"hard","usual",SEEDS,"frozen",None,None,None,prepare(mode))
    print(mode,{k:result[k] for k in ("wins","draws","losses","goals_for","goals_against","clean_wins")},flush=True)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(path)],check=True)
