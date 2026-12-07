"""Re-evaluate a hard-specific reference selected only from earlier hard fixtures."""
from pathlib import Path
import json
import subprocess
import sys

from collect_hard_defense_rl import FRESH,OUT
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play

SOURCE=ROOT/"runs/hard-development/backward-lofts/development/hard/ground"

if __name__=="__main__":
    group=sys.argv[1];seeds=dict(fresh=FRESH,confirmation=list(range(18725,18745)))[group]
    frozen_json(OUT/"archived-reference.json",dict(source=str(SOURCE),selection="Among historical configurations "
        "with at least forty distinct completed hard seeds, group by feature, checkpoint and tactics hashes, deduplicate "
        "by seed and select the largest mean goal difference. Prior sample: 60 hard games, 2.15 mean goal difference, "
        "0.57 goals conceded per game. The reference predates all 40 hard test fixtures. This is an archived policy."))
    dest=OUT/group/"hard_reference"
    stats=play(dest,"hard","usual",seeds,"frozen",None,None,None,SOURCE)
    print(group,{k:stats[k] for k in ("wins","clean_wins","goals_for","goals_against")},flush=True)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(dest)],check=True)
