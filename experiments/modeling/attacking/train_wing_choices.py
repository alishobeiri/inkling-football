"""Teach Inkling one-button decisions using goal outcomes with both menu orders."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache
from match_analysis import score_totals
from match_store import load_match,save
from test_clearance_heading import CACHE,SOURCE

WING=SOURCE.parent/"inside-runner";BRANCH=WING/"outcome-training";OUT=BRANCH/"adapter"
START=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation/resumable"
COACHED=WING/"coaching/development/coached"


def wait(p):
    while not p.is_file():time.sleep(4)
    return json.loads(p.read_text())


def cases(split):
    wait(BRANCH/f"{split}.json")
    return [dict(seed=int(path.stem.split("-")[-1]),**c) for path in sorted((BRANCH/split).glob("seed-*.json"))
            for c in json.loads(path.read_text())["cases"]]


def preferred(c):
    u,m=[c["outcomes"][k] for k in ("usual","mark")]
    old,new=(-u["ga"],u["gf"]),(-m["ga"],m["gf"])
    return None if old==new else c["facts"]["route" if new>old else "usual"]


def corpus(rows,system):
    rng=random.Random(76210);samples=[];counts=Counter();seeds=set()
    def message(s,t,k):return [dict(role="system",content=s),dict(role="user",content=t),dict(role="assistant",content=k)]
    for c in rows:
        k=preferred(c)
        if k is None:continue
        counts["mark" if k==c["facts"]["route"] else "usual"]+=1;seeds.add(c["seed"])
        for field in ("normal_order","reverse_order"):samples.append(message(system,c[field],k))
    # Rehearse football decisions outside this new prompt. Every label comes
    # from the existing hosted Inkling checkpoint's recorded response.
    first=len(samples);ledger=json.loads((START.parent/"phase-context-search/ranked-responses.json").read_text())
    assert ledger["keys"]
    for q,k in rng.sample(sorted(ledger["keys"].items()),min(len(ledger["keys"]),first)):
        samples.append(message(ledger["system"],q,k))
    report=dict(goal_decisive=dict(counts),independent_training_matches=len(seeds),wing_examples=first,rehearsal=len(samples)-first)
    save(OUT/"training-data.json",report)
    return samples,len(seeds)>=16 and min(counts["mark"],counts["usual"])>=4


def fit(samples, output=OUT, name="wing-marking-outcomes", starting_checkpoint=START/"training-checkpoint.txt"):
    from dotenv import load_dotenv
    import tinker
    from tml_renderers import renderers
    from train_tinker import action_datum
    load_dotenv(ROOT/".env");renderer=renderers.Inkling2(effort=0.0)
    start=starting_checkpoint.read_text().strip();service=tinker.ServiceClient()
    client=service.create_training_client_from_state(start).result()
    data=[action_datum(renderer,a) for a in samples];rng=random.Random(7761)
    for _ in range(2):
        rng.shuffle(data)
        for i in range(0,len(data),16):
            fw=client.forward_backward(data[i:i+16],"cross_entropy")
            opt=client.optim_step(tinker.AdamParams(learning_rate=.00008))
            fw.result();opt.result()
    state=client.save_state(name,ttl_seconds=604800).result()
    (output/"training-checkpoint.txt").write_text(state.path+"\n")
    sampler=client.save_weights_for_sampler(name,ttl_seconds=604800).result()
    (output/"sampler-checkpoint.txt").write_text(sampler.path+"\n")


def probe(rows,cp,system):
    labels={c[f] for c in rows for f in ("normal_order","reverse_order")}
    cache=DecisionCache(CACHE,system,cp)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:answers=dict(zip(labels,pool.map(cache.choose,labels),strict=True))
    finally:cache.db.close()
    counts=Counter()
    for c in rows:
        f=c["facts"];wanted=preferred(c);k=answers[c["normal_order"]];rev=answers[c["reverse_order"]]
        assert k in (f["route"],f["usual"]) and rev in (f["route"],f["usual"])
        v=c["outcomes"]["mark" if k==f["route"] else "usual"]
        counts.update(windows=1,same_order=int(k==rev),gf=v["gf"],ga=v["ga"],mark=int(k==f["route"]),
                      decisive=int(wanted is not None),correct=int(k==wanted),baseline_ga=c["outcomes"]["usual"]["ga"],
                      baseline_gf=c["outcomes"]["usual"]["gf"])
    return dict(counts)


def full(name,checkpoint):
    source=SOURCE if name=="usual" else COACHED;folder=OUT/"full"/name;folder.mkdir(parents=True,exist_ok=True)
    for f in ("features.json","tactics.txt"):shutil.copyfile(source/f,folder/f)
    (folder/"sampler-checkpoint.txt").write_text(checkpoint+"\n")
    seeds=list(range(8737,8777))
    subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--difficulty","medium",
                    "--view","12","--interval","1","--checkpoint",str(folder/"sampler-checkpoint.txt"),
                    "--cache",str(CACHE),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    scores=[]
    for seed in seeds:
        g=load_match(folder/f"match-{seed}.json");assert g["finished"] and g["seed"]==seed and g["frames"]==len(g["decisions"])==3001
        scores.append(g["score"])
    return dict(**score_totals(scores),scores=scores)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"design.json",dict(initialization=str((START/"training-checkpoint.txt").relative_to(ROOT)),
         teacher="From identical native states, choose the branch with fewer goals conceded in 14 seconds; break ties with goals scored. Ignore tied score outcomes. Supervise the same native button in both menu orders. Two epochs plus an equal number of rehearsal examples.",
         gate="Require goal differences on at least sixteen training seeds and four examples favoring each choice. On separate tuning and test seeds require at least one fewer concession than normal play and no more than the original model with this context, at most one lost attacking goal relative to normal play, and better order consistency than the original model. The full comparison uses forty new 11v11 matches, then the existing fresh medium/hard gate."))
    cfg=wait(COACHED/"features.json");system=cfg["wing_marking"]["system"];initial=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    rows=cases("train");samples,ready=corpus(rows,system)
    if not ready:
        save(OUT/"decision.json",dict(trained=False,reason="Insufficient independent goal-deciding examples."))
        print((OUT/"training-data.json").read_text(),flush=True);sys.exit()
    if not (OUT/"sampler-checkpoint.txt").is_file():fit(samples)
    cp=(OUT/"sampler-checkpoint.txt").read_text().strip()
    for split in ("tune","test"):
        data=cases(split);a=probe(data,initial,system);b=probe(data,cp,system)
        passed=b["ga"]<b["baseline_ga"] and b["ga"]<=a["ga"] and b["gf"]>=b["baseline_gf"]-1 and b["same_order"]>a["same_order"]
        save(OUT/f"{split}.json",dict(previous=a,trained=b,advance=passed))
        if not passed:
            save(OUT/"decision.json",dict(trained=True,stopped=split,full_matches=False));sys.exit()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={k:pool.submit(full,k,v) for k,v in (("usual",initial),("coached",initial),("trained",cp))}
        results={k:v.result() for k,v in jobs.items()}
    save(OUT/"full.json",results);v=results["trained"]
    if all(v["clean_wins"]>results[b]["clean_wins"] and v["goals_against"]<=results[b]["goals_against"] and
           v["wins"]>=results[b]["wins"]-1 for b in ("usual","coached")):
        from qualify_defensive_trials import qualification,twenty_clean_wins
        medium,m=qualification(OUT/"full/trained","medium")
        if m["passed"] and twenty_clean_wins(m["scores"]):qualification(medium,"hard")
