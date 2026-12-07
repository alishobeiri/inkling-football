"""Test whether the frozen Inkling responds to the marking facts or merely to menu order."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache,SCENARIO
from match_store import load_match,save
from player_context import system_prompt
from test_clearance_heading import CACHE,CONTROLS,DEV,SOURCE
from wing_marking import opportunity,describe

OUT=SOURCE.parent/"inside-runner/coaching"


if __name__=="__main__":
    model=json.loads((OUT.parent/"forecast/model.json").read_text())
    prompt=system_prompt(12,SCENARIO,1,(OUT/"fable.txt").read_text().strip())
    features=json.loads((SOURCE/"features.json").read_text())|{"wing_marking":dict(**model,system=prompt)}
    observed={}
    for seed in DEV:
        g=load_match(CONTROLS[int(seed>=7600)]/f"match-{seed}.json");g["features"]=features
        for i in range(len(g["decisions"])):
            f=opportunity(g,i)
            if f is not None:observed.setdefault(describe(f),dict(seed=seed,tick=i,facts=f))
    # Equal weight to the four phase / distance combinations where possible.
    groups=defaultdict(list)
    for v in observed.values():
        f=v["facts"];groups[f["phase"],f["near"]].append(v)
    rng=random.Random(2187)
    selected=[e for key in sorted(groups) for e in rng.sample(groups[key],min(16,len(groups[key])))]
    queries={}
    for e in selected:
        f=e["facts"];other=dict(f,phase="flight" if f["phase"]=="before" else "before")
        e["prompts"]={n:describe(facts,order) for n,facts,order in (
            ("observed",f,"neutral"),("reversed",f,"reverse"),("other_phase",other,"neutral"))}
        queries.update(dict.fromkeys(e["prompts"].values()))
    cache=DecisionCache(CACHE,prompt,(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers=dict(zip(queries,pool.map(cache.choose,queries),strict=True))
    finally:cache.db.close()
    counts=Counter()
    for e in selected:
        f=e["facts"];keys={n:answers[txt] for n,txt in e.pop("prompts").items()}
        assert all(k in (f["usual"],f["route"]) for k in keys.values())
        counts["cases"]+=1;counts["same_button_after_reversing"]+=keys["observed"]==keys["reversed"]
        counts["changed_when_only_phase_changed"]+=keys["observed"]!=keys["other_phase"]
        early=keys["observed"] if f["phase"]=="before" else keys["other_phase"]
        late=keys["observed"] if f["phase"]=="flight" else keys["other_phase"]
        counts["cover_before"]+=early==f["route"];counts["cover_after"]+=late==f["route"]
        e["answers"]=keys;e["original_text"]=describe(f)
    save(OUT/"choice-audit.json",dict(observed_unique=len(observed),counts=counts,examples=selected))
    print(dict(counts),flush=True)
