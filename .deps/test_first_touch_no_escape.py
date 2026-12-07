"""Replicate the first-touch cue without its generic escape-direction suggestion."""
import json
import shutil
import subprocess

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from test_hard_first_touch import player
from test_first_touch_danger_matches import SEEDS,STUDY


if __name__=="__main__":
    src=player("touch")
    folder=STUDY/"players/no_escape";folder.mkdir(exist_ok=True,parents=True)
    frozen_json(STUDY/"no-escape-design.json",dict(seeds=SEEDS,
        method="Of the first forty paired games, three first diverged on the escape direction. In those fixtures the menu "
        "lost one clean win and four goals scored, with identical goals conceded. This ablation is selected after the forty "
        "development fixtures. Test on the same independent twenty, without inspecting scores from those fixtures to select it."))
    cfg=json.loads((src/"features.json").read_text())
    cfg["passing_target_comparison"]["skip_first_touch_kinds"]=["space"]
    frozen_json(folder/"features.json",cfg)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (folder/name).exists():shutil.copyfile(src/name,folder/name)
        assert (folder/name).read_bytes()==(src/name).read_bytes()
    dest=STUDY/"no_escape"
    r=play(dest,"hard","usual",SEEDS,"frozen",None,None,None,folder)
    print({k:r[k] for k in ("wins","goals_for","goals_against","clean_wins")},flush=True)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(dest)],check=True)
