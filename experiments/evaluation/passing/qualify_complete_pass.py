"""Run the frozen medium qualification only after the matched score and native-referee checks pass."""
import json
import subprocess
import time
from compare_completed_review import OUT
from compare_dribble_pursuit import ROOT,CACHE
from match_store import save
from qualify_inkling import start,run

if __name__=="__main__":
    referee=OUT/"confirmation/referee-counts.json"
    while not referee.exists():time.sleep(2)
    from compare_referee_offsides import review
    review(OUT,"confirmation")
    result=json.loads((OUT/"confirmation.json").read_text())
    if result["selected"]=="guard" and result["match_gate"] and result["offside_gate"]:
        pointer=OUT/"official-medium.json"
        if pointer.exists():folder=ROOT/json.loads(pointer.read_text())["folder"]
        else:
            folder=start(OUT/"confirmation/medium/guard","medium");save(pointer,dict(folder=str(folder.relative_to(ROOT))))
        print(folder,flush=True)
        if not (folder/"result.json").exists():run(folder,CACHE.resolve())
        result=json.loads((folder/"result.json").read_text())
        print("official medium",{k:result[k] for k in ("wins","clean_wins","goals_for","goals_against","passed")},flush=True)
        if result["passed"]:
            target=OUT/"official-hard.json"
            if target.exists():hard=ROOT/json.loads(target.read_text())["folder"]
            else:
                hard=start(folder,"hard");save(target,dict(folder=str(hard.relative_to(ROOT))))
            if not (hard/"result.json").exists():run(hard,CACHE.resolve())
    else:print("did not qualify for promotion",result.get("match_gate"),result.get("offside_gate"))
