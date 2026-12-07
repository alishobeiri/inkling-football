"""Fine-tune one hosted Inkling checkpoint to rank defensive buttons by paired native score outcomes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import random
import shutil
import subprocess

from coach_marking_board import samples, score_cases, settings, system
from test_marking_assignments import OUT as PROJECT
from test_restart_flight import ROOT, SOURCE, OUT as FLIGHT, CACHE, qualification, twenty_clean_wins
from test_carry_pressure import improved
from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats
from player_context import messages_at
from sampling_protocol import MENU_SUFFIX

OUT=PROJECT/"rank-adapter"


def prepare(rows):
    pairs=[]
    seeds=set()
    situations=set()
    defensive=0
    for r in rows:
        for a,b in combinations(r["available"],2):
            va,vb=r["outcomes"][a],r["outcomes"][b]
            gf=va["gf"]-vb["gf"]
            ga=va["ga"]-vb["ga"]
            if (not gf and not ga) or gf*ga>0:
                continue
            pairs.append((r["map"],a,b) if gf-ga>0 else (r["map"],b,a))
            seeds.add(r["seed"])
            situations.add((r["seed"],r["tick"]))
            defensive+=bool(ga)
    save(OUT/"training-summary.json",dict(matches=len(seeds),positions=len(situations),
         preferred_pairs=len(pairs),pairs_that_change_concessions=defensive,total_eligible=len(rows)))
    return pairs


def retain(n,rng):
    examples={}
    paths=sorted((FLIGHT/"development/meet").glob("match-*.json"))
    for p in paths:
        g=load_match(p)
        for i in range(int(g["seed"])%19,len(g["decisions"]),19):
            a,b=messages_at(g,i)
            key=g["decisions"][i]["reply"]
            examples[(a["content"],b["content"])]=key
    pool=[(s.removesuffix(MENU_SUFFIX),t,k) for (s,t),k in sorted(examples.items())]
    return rng.sample(pool,min(len(pool),n))


def train(pairs):
    from dotenv import load_dotenv
    import tinker
    from tml_renderers import renderers
    import torch
    from train_action_rank import action_targets, ranking_loss
    from train_tinker import action_datum
    load_dotenv(ROOT/".env")
    renderer=renderers.Inkling2(effort=0.0)
    client=tinker.ServiceClient().create_training_client_from_state((SOURCE.parent/"training-checkpoint.txt").read_text().strip()).result()
    rng=random.Random(103827)
    data=[]
    coach=system("").removesuffix(MENU_SUFFIX)
    for text,best,other in pairs:
        geometry,menu=text.rsplit("\n",1)
        for ordering in (menu," | ".join(reversed(menu.split(" | ")))):
            prompt,targets=action_targets(renderer,coach,geometry+"\n"+ordering,[best,other])
            data.append(tinker.Datum(model_input=prompt,loss_fn_inputs={"target_tokens":targets,
                "weights":torch.zeros_like(targets,dtype=torch.float32),"outcomes":torch.tensor([1.,0.])}))
    keep=[action_datum(renderer,[dict(role="system",content=s),dict(role="user",content=q),
              dict(role="assistant",content=k)]) for s,q,k in retain(len(data),rng)]
    for epoch in range(2):
        rng.shuffle(data)
        rng.shuffle(keep)
        for j in range(0,len(data),16):
            fw=client.forward_backward_custom(data[j:j+16],ranking_loss)
            rehearsal=client.forward_backward(keep[j:j+16],"cross_entropy")
            step=client.optim_step(tinker.AdamParams(learning_rate=.000035))
            fw.result()
            rehearsal.result()
            step.result()
        print("finished ranking epoch",epoch+1,flush=True)
    checkpoint=client.save_state("marking-map-rank",ttl_seconds=604800).result()
    (OUT/"training-checkpoint.txt").write_text(checkpoint.path+"\n")
    weights=client.save_weights_for_sampler("marking-map-rank",ttl_seconds=604800).result()
    (OUT/"sampler-checkpoint.txt").write_text(weights.path+"\n")


def full(name,fs,cp,seeds):
    dest=OUT/"matches"/name
    dest.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(SOURCE/"tactics.txt",dest/"tactics.txt")
    shutil.copyfile(cp,dest/"sampler-checkpoint.txt")
    save(dest/"features.json",fs)
    subprocess.run([str(ROOT/".training/bin/python"),"evaluate_inkling.py",str(dest),"--view","12","--interval","1",
        "--difficulty","medium","--cache",str(CACHE),"--checkpoint",str(dest/"sampler-checkpoint.txt"),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    scores=[]
    passes=Counter()
    for seed in seeds:
        g=load_match(dest/f"match-{seed}.json")
        assert g["finished"] and len(g["decisions"])==3001
        scores.append(g["score"])
        passes.update(passing_stats(g))
    return dict(**score_totals(scores),scores=scores,passing=passes)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    seeds=list(range(10973,11013))
    save(OUT/"design.json",dict(seeds=seeds,horizon_seconds=14,epochs=2,learning_rate=.000035,
        method="Train on observed goal comparisons only. Prefer the button which improved at least one of goals for "
        "and against without worsening the other. Include both displayed menu orders and ordinary-action rehearsal "
        "from training matches, updating a single checkpoint. Use it throughout each actual full game.",
        gate="Require the trained checkpoint to match or beat both the original moves and the untrained map "
        "on concessions in 60 held-out match replays, retain all but one attacking goal versus the original "
        "and improve over both on goals against or goals for. Then improve defense in 40 disjoint full matches "
        "against both parents before fresh qualification."))
    pairs=prepare(samples("training",OUT)+samples("training-extra",OUT))
    if len(pairs)<30:
        save(OUT/"decision.json",dict(stopped="insufficient score-changing pairs"))
        return
    cpfile=OUT/"sampler-checkpoint.txt"
    if not cpfile.exists():
        train(pairs)
    reserved=samples("reserved-extra",OUT)
    base=Counter()
    for r in reserved:
        v=r["outcomes"][r["original"]]
        base.update(cases=1,gf=v["gf"],ga=v["ga"],box=v["box"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        old=pool.submit(score_cases,reserved,"map","")
        learned=pool.submit(score_cases,reserved,"map","",cpfile.read_text().strip())
        old,new=old.result(),learned.result()
    save(OUT/"reserved.json",dict(original=base,untrained=old,trained=new))
    print("reserved",base,old,new,flush=True)
    if new["gf"]<base["gf"]-1 or not all(new["ga"]<=b["ga"] and (new["ga"]<b["ga"] or new["gf"]>b["gf"]) for b in (base,old)):
        save(OUT/"decision.json",dict(stopped="reserved branches"))
        return
    parent=SOURCE/"sampler-checkpoint.txt"
    arms={"original":(settings("original",""),parent),"untrained":(settings("map",""),parent),"trained":(settings("map",""),cpfile)}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={k:pool.submit(full,k,fs,cp,seeds) for k,(fs,cp) in arms.items()}
        result={k:j.result() for k,j in jobs.items()}
    save(OUT/"full.json",result)
    if not all(improved(result["trained"],result[k]) for k in ("original","untrained")):
        save(OUT/"decision.json",dict(stopped="full matches"))
        return
    folder,r=qualification(OUT/"matches/trained","medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(folder,"hard")


if __name__=="__main__":
    main()
