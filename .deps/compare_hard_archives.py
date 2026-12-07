"""Compare two frozen 20-win medium players with the incumbent on fresh full matches."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

from compare_dribble_pursuit import ROOT, SOURCE, eligible, play
from match_store import load_match, save
from qualify_inkling import file_hash

OUT = ROOT/"runs/hard-development/archived-clean-winners"
OLD = ROOT/"runs/staged-reliability/medium"
ARMS = dict(usual=SOURCE, pressure=OLD/"20261202T163421775841Z", goal_kicks=OLD/"20261202T211339396545Z")
SEEDS = {"development": {"hard": list(range(15325,15345)), "medium": list(range(15325,15335))},
         "confirmation": {"hard": list(range(15345,15385)), "medium": list(range(15345,15365))}}


def first_changes(ordinary, alternative, seeds):
    changes = []
    for seed in seeds:
        def match(directory):
            return load_match(directory/f"match-{seed}.json")["decisions"]
        left, right = match(ordinary), match(alternative)
        for l, r in zip(left, right, strict=True):
            assert l["state"] == r["state"]
            if l["action"] != r["action"]:
                changes.append(dict(seed=seed, tick=l["frame"], before=l["reply"], after=r["reply"]))
                break
    return changes


def main(stage):
    OUT.mkdir(exist_ok=True)
    design = dict(stages=SEEDS,player_files={name:{k:file_hash(path/k) for k in ("features.json","sampler-checkpoint.txt","tactics.txt")}
                                             for name,path in ARMS.items()},
                  selection="Two distinct archived medium policies that won all 20 fresh matches and had the most clean wins. Break ties by prior goals conceded. Evaluate unchanged against both levels. Apply the existing paired hard and medium match gate on development and confirmation, with actual decisions verified to differ. Then require fresh perfect clean-win qualification.")
    design_path = OUT/"design.json"
    if design_path.exists():
        assert design == json.loads(design_path.read_text())
    else:
        save(design_path,design)
    if stage=="design":
        return
    modes = list(ARMS) if stage=="development" else ["usual",json.loads((OUT/"development.json").read_text())["selected"]]
    assert all(modes)
    results = {mode:{} for mode in modes}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(play,OUT/stage/level/m,level,"usual",seeds,"archive_comparison",None,None,None,ARMS[m]):(level,m)
                for level,seeds in SEEDS[stage].items() for m in modes}
        for job in as_completed(jobs):
            level,mode = jobs[job]
            r = results[mode][level] = job.result()
            assert json.loads((OUT/stage/level/mode/"settings.json").read_text())["system_sha256"] == json.loads((ARMS[mode]/"settings.json").read_text())["system_sha256"]
            print(level, mode, [r[k] for k in ("wins","clean_wins","goals_for","goals_against")], flush=True)
    for level,seeds in SEEDS[stage].items():
        for m in modes[1:]:
            changes = first_changes(OUT/stage/level/"usual", OUT/stage/level/m, seeds)
            results[m][level]["choices"] = dict(changed=len(changes),first_divergence=changes)
    candidates = [m for m in modes[1:] if eligible(results[m],results["usual"])]
    winner = max(candidates,key=lambda m:(results[m]["hard"]["clean_wins"], -results[m]["hard"]["goals_against"],
                                          results[m]["hard"]["goals_for"]),default=None)
    save(OUT/(stage+".json"), dict(results=results,selected=winner))
    print("selected",winner,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
