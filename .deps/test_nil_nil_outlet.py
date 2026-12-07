"""Test the first-touch outlet while the fixture is still scoreless, on previously unused hard seeds."""
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from test_receipt_outlet_matches import STUDY,player

OUT=STUDY/"scoreless"
GROUPS={"first":list(range(18885,18905)),"second":list(range(18905,18925))}


def prepare(mode):
    if mode=="usual":return player("usual")
    if mode not in ("scoreless","coached"):raise ValueError(mode)
    parent=player("coached" if mode=="coached" else "geometry")
    folder=OUT/("coached-player" if mode=="coached" else "player");folder.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((parent/"features.json").read_text())
    cfg["passing_target_comparison"]["receipt_outlet"]["at_nil_nil"]=True
    frozen_json(folder/"features.json",cfg)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (folder/name).exists():shutil.copyfile(parent/name,folder/name)
        assert (folder/name).read_bytes()==(parent/name).read_bytes()
    return folder


if __name__=="__main__":
    phase,mode=sys.argv[1:]
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=GROUPS,method="Test only the frozen geometry menu restricted to a 0-0 score. "
        "In the earlier forty, fixtures first changed when level gained six scored and five fewer conceded; fixtures first "
        "changed when ahead lost eleven scored and conceded one fewer. This post-hoc split can be confounded by later actions. "
        "Apply an actual scoreboard gate and compare with the incumbent on forty different hard seeds. Promotion requires "
        "fewer concessions, more clean wins, no fewer wins and at least 95 percent of incumbent scoring across the two groups, "
        "and no increase in concessions in the second group. Check that each first change occurs at 0-0."))
    d=OUT/phase/mode
    if mode=="coached":
        frozen_json(OUT/"coached-design.json",dict(seeds=GROUPS,method="Same 0-0 restriction with the jointly coached words. "
            "In the previous forty, games first changed at 0-0 gained three goals scored and conceded five fewer across the "
            "two groups. Games first changed with a lead lost nine goals scored with level total concessions. Test actual "
            "scoreboard routing on the distinct forty paired seeds, using the same published promotion criteria."))
    result=play(d,"hard","usual",GROUPS[phase],"frozen",None,None,None,prepare(mode))
    print(phase,mode,{k:result[k] for k in ("wins","draws","losses","goals_for","goals_against","clean_wins")},flush=True)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(d)],check=True)
