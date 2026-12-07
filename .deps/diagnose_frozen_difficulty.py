"""Replay the current passing player's full medium seed list against the native hard opponent."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from qualify_inkling import file_hash

MEDIUM=ROOT/"runs/staged-reliability/medium/20261203T024811016895Z"
OUT=ROOT/"runs/difficulty-benchmark/current-passing"
HARD=OUT/"hard"
CACHE=ROOT/"runs/reliability/v03/hosted-actions.sqlite"


def prepare():
    HARD.mkdir(parents=True,exist_ok=True)
    policy=json.loads((MEDIUM/"frozen.json").read_text())
    for name,digest in policy["files"].items():
        source=MEDIUM/name
        assert file_hash(source)==digest
        dest=HARD/name
        if dest.exists():
            assert file_hash(dest)==digest
        else:
            shutil.copyfile(source,dest)
    assert len(set(policy["seeds"]))==len(policy["seeds"])==20
    design=dict(policy_source=str(MEDIUM),policy_sha256=policy["files"],seeds=policy["seeds"],
                settings={"medium":.60,"hard":.95},purpose="Diagnostic only. Compare all 20 preselected seeds from the current medium qualification. Use the frozen checkpoint, tactics, one-tick cadence, and full 11v11 settings at both levels.")
    if (OUT/"design.json").exists():
        assert design==json.loads((OUT/"design.json").read_text())
    save(OUT/"design.json",design)
    return policy["seeds"]


def play(seeds):
    subprocess.run([str(ROOT/".training/bin/python"),str(ROOT/"evaluate_inkling.py"),str(HARD),
                    "--diagnostic","--difficulty","hard","--checkpoint",str(HARD/"sampler-checkpoint.txt"),
                    "--view","12","--interval","1","--cache",str(CACHE),"--seeds",*map(str,seeds)],check=True,cwd=ROOT)


def box_visits(game):
    side=None
    visited=False
    c=Counter()
    for r in game["decisions"]:
        s=r["state"]
        if s["mode"]!="normal":
            side=None
            visited=False
            continue
        owner=s["possession"][0]
        if owner==-1:
            continue
        if side!=owner:
            visited=False
            side=owner
        x,y=s["ball"][:2]
        if (x if owner==0 else -x)*54.4>=54.4-16.5 and abs(y)*83.6<=20.16 and not visited:
            c["our_box_attacks" if owner==0 else "opposing_box_attacks"]+=1
            visited=True
    return c


def report(seeds):
    src=json.loads((MEDIUM/"settings.json").read_text())
    newer=json.loads((HARD/"settings.json").read_text())
    assert src["scenario"]=="11_vs_11_stochastic" and newer.pop("scenario")=="11_vs_11_hard_stochastic"
    assert newer.pop("evaluation_purpose")=="diagnostic"
    del src["scenario"]
    assert src==newer
    assert (HARD/"player.txt").read_bytes()==(MEDIUM/"player.txt").read_bytes()
    result={}
    both={}
    for level,folder in (("medium",MEDIUM),("hard",HARD)):
        scores=[]
        totals=Counter()
        for seed in seeds:
            g=load_match(folder/f"match-{seed}.json")
            assert g["finished"] and g["seed"]==seed and g["frames"]==len(g["decisions"])==3001
            scores.append(g["score"]);both.setdefault(seed,{})[level]=g["score"]
            totals.update(box_visits(g))
            totals.update(passing_stats(g))
        result[level]=dict(**score_totals(scores),scoreless=sum(a==0 for a,b in scores),passing_and_box_visits=totals)
    def audit(group):
        args=[str(ROOT/".football/bin/python"),str(ROOT/"verify_evaluation.py"),*[str(HARD/f"match-{s}.json") for s in group],"--cache",str(CACHE)]
        return [json.loads(line) for line in subprocess.check_output(args,cwd=ROOT,text=True).splitlines()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        checks=[r for group in pool.map(audit,[seeds[i::3] for i in range(3)]) for r in group]
    verified_medium=[json.loads(s) for s in (MEDIUM/"native-replay-audit.txt").read_text().splitlines()]
    for level,records in (("medium",verified_medium),("hard",checks)):
        assert len(records)==20 and {r["seed"] for r in records}==set(seeds)
        assert all(r["verified_decisions"]==3001 and r["score"]==both[r["seed"]][level] for r in records)
    save(OUT/"hard-native-replay.json",checks)
    save(OUT/"comparison.json",dict(summary=result,by_seed=both,verified_decisions_per_level=60020))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    seeds=prepare()
    if sys.argv[1]=="play":
        play(seeds)
    elif sys.argv[1]=="report":
        report(seeds)
