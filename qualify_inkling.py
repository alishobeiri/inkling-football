"""Freeze a policy, play twenty fresh full matches, and verify each clean win before promotion."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import secrets
import shutil
import subprocess

from match_analysis import goal_rates, score_totals
from match_store import load_match, save

ROOT = Path(__file__).resolve().parent
LADDER = ROOT / "runs/staged-reliability"
SCENARIOS = {"medium":"11_vs_11_stochastic","hard":"11_vs_11_hard_stochastic"}


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def twenty_clean_wins(scores):
    return len(scores)==20 and all(us>0 and them==0 for us,them in scores)


def medium_qualified(ladder=LADDER):
    for result in (ladder/"medium").glob("*/result.json"):
        outcome = json.loads(result.read_text())
        if not outcome.get("passed") or not twenty_clean_wins(outcome.get("scores",[])):
            continue
        folder = result.parent
        freeze = json.loads((folder/"frozen.json").read_text())
        settings = json.loads((folder/"settings.json").read_text())
        if settings["scenario"] != SCENARIOS["medium"] or freeze["difficulty"] != "medium":
            continue
        if outcome.get("verified") != freeze["seeds"] or len(set(freeze["seeds"])) != 20:
            continue
        if any(file_hash(folder/name)!=signature for name,signature in freeze["files"].items()):
            continue
        if outcome["settings_sha256"] != file_hash(folder/"settings.json"):
            continue
        if all(file_hash(folder/f"match-{s}.json") == outcome["traces"][str(s)] for s in freeze["seeds"]):
            return True
    return False


def require_medium_first(scenario):
    if scenario == SCENARIOS["hard"] and not medium_qualified():
        raise ValueError("Hard opens after one frozen policy wins 20 fresh full medium matches with zero goals conceded.")


def start(source, level):
    require_medium_first(SCENARIOS[level])
    settings = json.loads((source/"settings.json").read_text())
    if settings.get("render"):
        raise ValueError("Select a headless full-match policy for qualification.")
    # Exclude all previously used match seeds, including abandoned prefixes and prior qualification plans.
    used = {int(p.stem.split("-")[-1]) for pattern in ("match-*.json","progress-*.json","seed-*.json","seed-*.npz")
            for p in (ROOT/"runs").rglob(pattern) if p.stem.split("-")[-1].isdigit()}
    for path in LADDER.glob("*/*/frozen.json"):
        used.update(json.loads(path.read_text())["seeds"])
    seeds = []
    while len(seeds)<20:
        s=secrets.randbelow(2_000_000_000)
        if s not in used and s%2==len(seeds)%2:
            seeds.append(s)
            used.add(s)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = LADDER/level/stamp
    folder.mkdir(parents=True)
    files=["tactics.txt"]
    if settings["view"]==12:
        files.append("features.json")
    for name in files:
        shutil.copyfile(source/name,folder/name)
    if settings.get("sampler_checkpoint"):
        (folder/"sampler-checkpoint.txt").write_text(settings["sampler_checkpoint"]+"\n")
        files.append("sampler-checkpoint.txt")
    save(folder/"frozen.json",dict(source=str(source.resolve()),difficulty=level,seeds=seeds,
         blocks=[seeds[:10],seeds[10:]],files={name:file_hash(folder/name) for name in files},
         source_settings=settings))
    return folder


def run(folder, cache):
    design = json.loads((folder/"frozen.json").read_text())
    level=design["difficulty"]
    require_medium_first(SCENARIOS[level])
    settings = design["source_settings"]
    if any(file_hash(folder/name)!=signature for name,signature in design["files"].items()):
        raise ValueError("The frozen qualification inputs changed.")
    cmd=[str(ROOT/".training/bin/python"),str(ROOT/"evaluate_inkling.py"),str(folder),"--difficulty",level,
         "--interval",str(settings["interval"]),"--view",str(settings["view"]),"--cache",str(cache)]
    if settings.get("sampler_checkpoint"):
        cmd.extend(["--checkpoint",str(folder/"sampler-checkpoint.txt")])
    subprocess.run(cmd+["--seeds",*map(str,design["seeds"])],check=True)
    actual=json.loads((folder/"settings.json").read_text())
    if actual.get("scenario") != SCENARIOS[level] or actual.get("evaluation_purpose") == "diagnostic":
        raise ValueError("Expected a qualification run on the designated difficulty.")
    # Compare the source and evaluation code fingerprints. Older optional hash fields only apply if set.
    for k,val in settings.items():
        if k not in ("scenario","system_sha256","evaluation_purpose") and actual.get(k)!=val:
            raise ValueError(f"The frozen source policy differs in {k}")
    verified=[]
    scores=[]
    paths=[]
    for seed in design["seeds"]:
        path=folder/f"match-{seed}.json"
        match=load_match(path)
        if not match["finished"] or match["frames"]!=3001 or match["seed"]!=seed:
            raise ValueError(f"Incomplete qualification game {seed}")
        paths.append(path)
        scores.append(match["score"])
    passed=len(set(design["seeds"]))==20 and twenty_clean_wins(scores)
    if passed:
        subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/"verify_evaluation.py"),*map(str,paths),
                        "--cache",str(cache)],check=True)
        verified=design["seeds"]
    totals=score_totals(scores)
    result=dict(passed=passed,verified=verified,**totals,**goal_rates(totals),scores=scores,
                settings_sha256=file_hash(folder/"settings.json"),
                traces={str(seed):file_hash(path) for seed,path in zip(design["seeds"],paths)})
    save(folder/"result.json",result)
    print(json.dumps({k:result[k] for k in ("passed","goals_for","goals_against",
                                            "goal_difference_per_match","wins","clean_wins")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source",type=Path,help="A frozen policy with a completed development evaluation")
    g.add_argument("--resume",type=Path,help="An existing staged qualification folder")
    p.add_argument("--difficulty",choices=SCENARIOS,default="medium")
    p.add_argument("--cache",type=Path,required=True)
    a=p.parse_args()
    folder=a.resume or start(a.source,a.difficulty)
    print(folder,flush=True)
    run(folder,a.cache.resolve())
