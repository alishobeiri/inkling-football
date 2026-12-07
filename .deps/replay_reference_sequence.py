"""Compare a reference's first touch with its response to what happens on subsequent ticks."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

from branch_runner_or_carrier import CACHE,PARENT,ROOT
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from inspect_reference_regains import OUT as PROJECT,model_and_env,ranks
from match_store import save
from replay_own_half_recovery import engine
from test_central_regain import OUT as CENTRAL,BASE

OUT=PROJECT/"through-reception"
MODES=("usual","carrier","receiver")


@contextmanager
def predictor():
    child=subprocess.Popen([str(ROOT/".training/bin/python"),__file__,"--predict"],
                           text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        def ask(window):
            child.stdin.write(json.dumps(list(window),default=lambda x:x.tolist())+"\n")
            child.stdin.flush()
            result=child.stdout.readline()
            if not result:
                raise RuntimeError("Reference inference stopped")
            return json.loads(result)
        yield ask
    finally:
        child.stdin.close()
        child.stdout.close()
        if child.wait():
            raise RuntimeError("Reference subprocess failed")


def next_reference(mode,states,f,raw_window,reserved,predict):
    h=len(states)-1
    s=states[-1]
    if h>=(12 if mode=="carrier" else 25) or s["mode"]!="normal" or s["score"]!=states[0]["score"] or s["possession"][0]==1:
        return None,None
    if mode=="carrier" and (s["active"]!=f["shirt"] or s["possession"][0]==0 and s["possession"][1]!=f["shirt"]):
        return None,None
    new=next((i for i,z in enumerate(states) if z["possession"][0]==0 and z["possession"][1]!=f["shirt"]),None)
    if new is not None and (h-new>=3 or s["active"]!=states[new]["possession"][1]):
        return None,None
    if reserved is not None and reserved[0]==s["active"]:
        return reserved[1],None
    if any(k is None for _,k in raw_window):
        return None,None
    ranked=predict(raw_window)
    if not h:
        assert ranked["key"]==f["key"] and ranked["next_key"]==f["follow"]
    next_key=ranked["next_key"]
    return ranked["key"],(s["active"],next_key) if next_key else None


def run():
    OUT.mkdir(exist_ok=True)
    sets=dict(development=sorted((CENTRAL/"development/regular").glob("match-*.json")),
              confirmation=sorted(BASE.glob("match-*.json")))
    save(OUT/"design.json",dict(seeds={k:[p.stem for p in v] for k,v in sets.items()},method=(
        "Use the same nonoverlapping true central regains as the one-button reference experiment. Verify its "
        "first choice from eight raw observations, then request a fresh reference decision after each "
        "native tick for at most 1.2 seconds with the original carrier, or up to 2.5 seconds including "
        "flight and the receiver's first three ticks. Stop on an opposing touch or a restart. Resume "
        "the actual Inkling policy. Both variants are offline teacher diagnostics. Require fewer own-half "
        "giveaways within three seconds, no fewer controlled exits, no extra concessions, at least 90% "
        "of original goals for, and the same improvements on forty held-out fixtures.")))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    eligible=list(MODES[1:])
    try:
        for stage,files in sets.items():
            cs=collect(files,stage,cache,OUT,__file__)
            totals={m:Counter() for m in MODES}
            for r in cs:
                for m,o in r["outcomes"].items():
                    totals[m].update(cases=1,**{k:o[k] for k in (
                        "early_giveaway","exit","teammate","kept_three","kept_five","gf","ga","reference_steps")})
            old=json.loads((PROJECT/"two-buttons"/(stage+".json")).read_text())["totals"]["usual"]
            assert all(totals["usual"][k]==old[k] for k in ("cases","early_giveaway","exit","gf","ga"))
            b=totals["usual"]
            eligible=[m for m in eligible if (a:=totals[m])["early_giveaway"]<b["early_giveaway"] and
                      a["exit"]>=b["exit"] and a["ga"]<=b["ga"] and a["gf"]>=.9*b["gf"]]
            save(OUT/(stage+".json"),dict(totals=totals,eligible=eligible))
            print(stage,totals,eligible,flush=True)
            if not eligible:
                break
        save(OUT/"decision.json",dict(stage=stage,eligible=eligible))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--predict"]:
        import torch
        torch.set_num_threads(1)
        ref,model=model_and_env()
        with torch.inference_mode():
            for line in sys.stdin:
                print(json.dumps(ranks(ref,model,json.loads(line))[0]),flush=True)
    elif sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],study="sequence")
    else:
        run()
