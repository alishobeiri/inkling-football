"""Learn defender choices from actual football branches, and compare two coaches on reserved positions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from branch_central_break import OUT as BRANCH,TRAIN
from evaluate_inkling import DecisionCache
from match_analysis import score_totals
from match_store import load_match,save
from sampling_protocol import policy_id
from test_central_break import CACHE,SOURCE,configuration
from player_context import messages_at
from train_wing_choices import fit
from qualify_defensive_trials import qualification,twenty_clean_wins

OUT=BRANCH/"refinement"
BASE=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
SYSTEM=configuration("switch")["central_break"]["system"]


def cases(split):
    while not (BRANCH/f"{split}.json").exists():time.sleep(3)
    return [dict(seed=s["seed"],**c) for p in sorted((BRANCH/split).glob("seed-*.json"))
            for s in [json.loads(p.read_text())] for c in s["cases"]]


def label(c):
    options={k:c["outcomes"][k] for k in c["menu"]}
    for name,metric,margin in [
        ("goals against",lambda o:-o["ga"],1),("goals for",lambda o:o["gf"],1),
        ("box entry before regain",lambda o:-int(o["box_before_regain"]),1),
        ("box exposure",lambda o:-o["box_ticks"],8),
        ("regain within three seconds",lambda o:int(o["first_regain"] is not None and o["first_regain"]<=30),1)]:
        values={k:metric(o) for k,o in options.items()}
        best=max(values.values())
        options={k:o for k,o in options.items() if best-values[k]<margin}
        if len(options)==1:
            return next(iter(options)),name
    return None,None


def train(data):
    rng=random.Random(736624)
    def example(s,q,k):return [dict(role="system",content=s),dict(role="user",content=q),dict(role="assistant",content=k)]
    samples=[];reasons=Counter();choices=Counter()
    for row in data:
        k,reason=label(row)
        if k:
            reasons[reason]+=1;choices[k]+=1
            for field in ("prompt","reverse_prompt"):
                samples.extend([example(SYSTEM,row[field],k)]*(3 if reason.startswith("goals") else 1))
    rng.shuffle(samples)
    samples=samples[:480];num=len(samples)
    # Find the two actual rehearsal systems via an earlier, disjoint training match.
    first=load_match(next(TRAIN.glob("match-*.json")))
    passing=first["features"]["pass_length"]["system"]
    ranked=next(s[0]["content"] for i in range(len(first["decisions"])) if (s:=messages_at(first,i))[0]["content"]!=passing)
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    for s,size in ((passing,num//2),(ranked,num-num//2)):
        old=db.execute("SELECT observation,result FROM decisions WHERE policy=? ORDER BY observation",(policy_id(BASE,s),)).fetchall()
        src=rng.sample(old,min(size,len(old)))
        samples.extend(example(s,q,json.loads(v)["key"]) for q,v in src)
    db.close()
    save(OUT/"training-data.json",dict(positions=len(data),matches=len({c["seed"] for c in data}),targets=choices,reasons=reasons,
                                        defensive=num,rehearsal=len(samples)-num))
    if not (OUT/"sampler-checkpoint.txt").exists():
        fit(samples,OUT,"central-defensive-choices",SOURCE.parent/"training-checkpoint.txt")
    return (OUT/"sampler-checkpoint.txt").read_text().strip()


def coach(data):
    folder=OUT/"coaching";folder.mkdir(exist_ok=True)
    if not (folder/"fable.txt").exists():
        from football_loop import coach as request_coaching
        reasons=Counter();examples=[]
        for c in data:
            k,signal=label(c)
            if k:
                reasons[signal]+=1
                if signal=="goals against" and len(examples)<10:
                    examples.append(dict(observation=c["prompt"],buttons=c["outcomes"]))
        games=[load_match(TRAIN/f"match-{s}.json") for s in (9573,9584,9597)]
        spec=("Write at most 65 words for a player choosing its first button during a central defensive transition. "
              "Tell it when to stay with the current shirt, turn early, or request a native switch. Each switch takes a tick and "
              "the new shirt might already be moving. It receives only the listed buttons, goal-side position, distance "
              "to the projected route, teammate advantage, and whether the last switch changed the shirt. "
              "Use these training-only outcomes from paired replays with identical starting states. "
              "The goal counts are changes in the next 16 seconds. "+json.dumps(dict(labels=reasons,examples=examples)))
        (folder/"fable.txt").write_text(request_coaching(games,folder,spec).strip()+"\n")


def evaluate(rows,checkpoint,system):
    cache=DecisionCache(CACHE,system,checkpoint)
    queries=sorted({c[n] for c in rows for n in ("prompt","reverse_prompt")})
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:answer=dict(zip(queries,pool.map(cache.choose,queries)))
    finally:cache.db.close()
    result={}
    for field in ("prompt","reverse_prompt"):
        val=Counter()
        for c in rows:
            k=answer[c[field]]
            val["windows"]+=1;val["outside"]+=k not in c["menu"]
            val["order_agreement"]+=answer[c["prompt"]]==answer[c["reverse_prompt"]]
            val["switch"]+=k=="w"
            if k not in c["outcomes"]:continue
            o=c["outcomes"][k]
            val.update(ga=o["ga"],gf=o["gf"],box=int(o["box_before_regain"]),early_box_frames=o["box_ticks"])
        result[field]=val
    return result


def full(name,checkpoint,system,seeds,parent=OUT):
    p=parent/"matches"/name;p.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(SOURCE/"tactics.txt",p/"tactics.txt")
    (p/"sampler-checkpoint.txt").write_text(checkpoint+"\n")
    fs=configuration("usual" if name=="usual" else "switch")
    if name!="usual":fs["central_break"]["system"]=system
    save(p/"features.json",fs)
    subprocess.run([str(ROOT/".training/bin/python"),"evaluate_inkling.py",str(p),"--view","12","--interval","1","--difficulty","medium",
                    "--cache",str(CACHE),"--checkpoint",str(p/"sampler-checkpoint.txt"),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    scores=[]
    for seed in seeds:
        g=load_match(p/f"match-{seed}.json");assert g["finished"] and len(g["decisions"])==g["frames"]==3001
        scores.append(g["score"])
    return dict(**score_totals(scores),scores=scores)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    training=cases("train")
    if "--coach" in sys.argv:
        coach(training);return
    if "--assess-coaches" in sys.argv:
        rows=cases("held-out")
        texts={"original":SYSTEM}
        for name in ("astra","fable"):
            texts[name]=SYSTEM+"\n"+(OUT/"coaching"/f"{name}.txt").read_text().strip()
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs={k:pool.submit(evaluate,rows,BASE,s) for k,s in texts.items()}
            reports={k:j.result() for k,j in jobs.items()}
        save(OUT/"coaching/held-out.json",reports)
        print(reports,flush=True);return
    seeds=list(range(10121,10161))
    save(OUT/"design.json",dict(matches=seeds,teacher="Prioritize reduced goals against and increased goals for. Break ties with preventing a box entry, at least eight fewer box-occupancy ticks or winning the ball within three seconds. Drop unresolved ties. Rehearse the existing passing model and train using both menu orders.",
        selection="On the separate 20-match branch set require all buttons evaluated and in-menu, no increased goals against or more than one lost goal for against both usual and the original defensive prompt in either menu order, plus a concession reduction or fewer box entries across the two orders vs original. Then compare against the usual checkpoint on 40 fresh full matches."))
    with ThreadPoolExecutor(max_workers=2) as pool:
        newjob=pool.submit(train,training)
        coachjob=pool.submit(subprocess.run,[str(ROOT/".football/bin/python"),__file__,"--coach"],cwd=ROOT,check=True)
        updated=newjob.result();coachjob.result()
    rows=cases("held-out")
    variants={"original":(BASE,SYSTEM),"trained":(updated,SYSTEM)}
    for name in ("astra","fable"):
        variants[name]=(BASE,SYSTEM+"\n"+(OUT/"coaching"/f"{name}.txt").read_text().strip())
    result={k:evaluate(rows,*v) for k,v in variants.items()}
    usual={name:sum(c["outcomes"][c["usual"]][name] for c in rows) for name in ("ga","gf","box_before_regain")}
    eligible=[]
    for name,report in result.items():
        if name=="original":continue
        has_gain=False
        for field,v in report.items():
            b=result["original"][field]
            if v["outside"] or v["ga"]>min(b["ga"],usual["ga"]) or v["gf"]<max(b["gf"],usual["gf"])-1:break
            has_gain |= v["ga"]<b["ga"] or v["box"]<b["box"]
        else:
            if has_gain:eligible.append(name)
    save(OUT/"held-out.json",dict(candidates=result,usual=usual,eligible=eligible))
    print("Held-out branches",usual,result,eligible,flush=True)
    if not eligible:
        save(OUT/"decision.json",dict(stopped="reserved branch outcomes"));return
    best=min(eligible,key=lambda n:(sum(v["ga"] for v in result[n].values()),sum(v["box"] for v in result[n].values()),-sum(v["gf"] for v in result[n].values())))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={k:pool.submit(full,k,*v,seeds) for k,v in (("usual",(BASE,SYSTEM)),(best,variants[best]))}
        scores={k:j.result() for k,j in jobs.items()}
    save(OUT/"full.json",scores);a,b=scores[best],scores["usual"]
    advance=(a["clean_wins"]>b["clean_wins"] and a["goals_against"]<=b["goals_against"] and a["wins"]>=b["wins"]-1 and a["goals_for"]>=.85*b["goals_for"])
    save(OUT/"decision.json",dict(selected=best,advance_to_qualification=advance))
    if advance:
        source=OUT/"matches"/best
        subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(source/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],cwd=ROOT,check=True)
        m,r=qualification(source,"medium")
        if r["passed"] and twenty_clean_wins(r["scores"]):qualification(m,"hard")


if __name__=="__main__":
    main()
