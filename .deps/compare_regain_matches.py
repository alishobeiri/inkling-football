"""Full medium fixtures for candidate policies that preserve a contested recovery."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys
from compare_dribble_pursuit import ROOT,play
from compare_clean_defenses import frozen_json
from compare_leading_offsides import OUT as SOURCE
from probe_regain_balance import OUT

BASE=SOURCE/"confirmation/medium/score"
SEEDS={"development":list(range(17005,17025)),"confirmation":list(range(17025,17045))}
def baseline(stage):
    folder=OUT/"full-matches"/stage/"medium/usual"
    return play(folder,"medium","usual",SEEDS[stage],"unused_frozen_comparison",None,None,None,BASE)
if __name__=="__main__":
    stage=sys.argv[1]
    d=OUT/"full-matches";d.mkdir(exist_ok=True)
    frozen_json(d/"fixtures.json",SEEDS)
    b=baseline(stage)
    print(stage,{k:b[k] for k in ("wins","clean_wins","goals_for","goals_against")},flush=True)
