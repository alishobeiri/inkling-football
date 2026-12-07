"""Apply the available-action menu to the frozen passing checkpoint and compare identical medium seeds."""
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats
from qualify_defensive_trials import CACHE


def main(folder):
    frozen = json.loads((folder/"frozen.json").read_text())
    assert frozen["difficulty"] == "medium"
    source = Path(frozen["source"])
    dest = source.parents[1]/"available-actions"
    dest.mkdir(exist_ok=True)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        shutil.copyfile(folder/name, dest/name)
    features = json.loads((folder/"features.json").read_text())
    assert "pass_length" in features and "action_availability" not in features
    save(dest/"features.json", dict(features, action_availability="duplicate_only"))
    seeds = frozen["seeds"]
    save(dest/"comparison-design.json", dict(source=str(folder.resolve()), seeds=seeds,
         difference="Exclude inactive buttons and replace a duplicate continuation when the two ranked options have the same effect. Same hosted checkpoint, passing prompt and random seed. Record both controllers' completed games."))
    subprocess.run([str(ROOT/".training/bin/python"),"evaluate_inkling.py",str(dest),"--view","12",
                    "--interval","1","--difficulty","medium","--cache",str(CACHE),"--checkpoint",
                    str(dest/"sampler-checkpoint.txt"),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    result = {}
    streams = {}
    for label, base in (("original",folder),("filtered",dest)):
        scores = []
        passes = Counter()
        streams[label] = []
        for seed in seeds:
            g = load_match(base/f"match-{seed}.json")
            assert len(g["decisions"]) == g["frames"] == 3001 and g["finished"]
            scores.append(g["score"])
            passes.update(passing_stats(g))
            streams[label].append([row["reply"] for row in g["decisions"]])
        result[label] = dict(**score_totals(scores), passing=passes, scores=scores)
    result["same_all_buttons"] = sum(a == b for a,b in zip(streams["original"],streams["filtered"]))
    save(dest/"paired-comparison.json",result)
    changed = [s for s,a,b in zip(seeds,streams["original"],streams["filtered"]) if a != b]
    examples = (changed + [s for s in seeds if s not in changed])[:3]
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",
                    *[str(dest/f"match-{s}.json") for s in examples],"--cache",str(CACHE)],cwd=ROOT,check=True)
    print("Same full decision sequence",result["same_all_buttons"],"of",len(seeds),flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
