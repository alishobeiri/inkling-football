"""Fill the missing action returns and let both coaches revise the first defensive decision."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from learn_hard_defensive_examples import OUT as BASE
from match_store import load_match,save
from play_crowded_warning import read
import probe_incoming_receiver_policy as reactive
from recovery_examples import SYSTEM,offer
from sampling_protocol import MENU_SUFFIX

OUT=BASE/"coaching"
METRICS=("gf","ga","box","regained")


def wait_for(path):
    deadline=monotonic()+1200
    while not path.exists():
        if monotonic()>deadline:raise TimeoutError(path)
        sleep(2)


def records(stage,files,cfg):
    cases=[]
    for p in files:
        name=p.name.replace("match-","seed-")
        rs=read(BASE/stage/name)["records"]
        if not rs:continue
        extra={r["tick"]:r for r in read(OUT/stage/name)["records"]}
        game=load_match(p)
        for r in rs:
            tag=r["tag"]
            alt=r if r["chosen"]==tag["alternative"] else extra.pop(r["tick"])
            assert tag==alt["tag"] and r["arms"]["current"]["end_hash"]==alt["arms"]["current"]["end_hash"]
            text,reconstructed=offer(game["decisions"],r["tick"],tag["original"],cfg)
            assert reconstructed==tag
            def outcome(z):
                values={k:int(z[k]) for k in METRICS}
                return dict(**values,won_within_3s=int(z["regain_tick"] is not None and z["regain_tick"]<=30))
            cases.append(dict(seed=r["seed"],tick=r["tick"],text=text,current=tag["original"],
                            alternative=tag["alternative"],first=r["chosen"],
                            returns={tag["original"]:outcome(r["arms"]["current"]),tag["alternative"]:outcome(alt["arms"]["read"])}))
        assert not extra
    return cases


def draft(cases,files):
    path=OUT/"fable.txt"
    if path.exists():return
    from dotenv import load_dotenv
    from football_loop import coach
    evidence=[];counts=Counter()
    for r in cases:
        a,b=(r["returns"][r[k]] for k in ("current","alternative"))
        def score(z):
            return z["gf"]-z["ga"]-.2*z["box"]+.1*z["won_within_3s"]
        d=score(b)-score(a)
        group="helped" if d>0 else "hurt" if d<0 else "tied"
        counts[group]+=1
        if counts[group]<=5:evidence.append(r)
    save(OUT/"coaching-evidence.json",dict(examples=evidence,counts=counts))
    instruction=("Draft one short instruction, up to 70 words, coaching Inkling's next defensive movement "
        "just after the opponent takes the ball in our half. Its menu shows two legal movements, their approximate "
        "gap to the future carrier and goal-side position, covering teammates, and the direction and recoveries from nine broadly "
        "similar reference possessions. The other option is the team's usual movement. It must make its own choice, "
        "without a guaranteed recipient, tackle or ball path. When can it challenge and when should it recover inside? "
        "Use the measured paired results below. Give only the instruction. "+json.dumps(dict(counts=counts,examples=evidence)))
    load_dotenv(ROOT/".env")
    path.write_text(coach([load_match(p) for p in files[:2]],OUT,instruction).strip()+"\n")


def main():
    OUT.mkdir(exist_ok=True)
    cfg=read(BASE/"model.json");fixtures=groups()
    frozen_json(OUT/"design.json",dict(method="Replay the missing reference-direction alternative on all original openings where the initial factual prompt chose the incumbent button. Both continuations keep the same interactive player after the choice. Astra and Fable receive only the first 40 games' paired field examples. Test their revised initial instruction on the held-out 40. Require at least five different first choices, no more goals conceded, no lower goal difference than incumbent, plus fewer goals against or fewer central entries or more quick recoveries. Require no worse goals against or goal difference than the original factual instruction in the held-out set as well."))
    p=fixtures["screen"][0].parent
    cache=DecisionCache(CACHE,"",(p/"sampler-checkpoint.txt").read_text().strip())
    specialists=read(p/"features.json")["passing_target_comparison"]
    for name in ("hard_defense_rl","receipt_outlet"):
        if sampler:=specialists.get(name,{}).get("sampler"):
            msg=specialists[name+"_system"]
            cache.specialists[msg]=DecisionCache(CACHE,msg,sampler)
    try:
        reports={}
        for stage in ("screen","second"):
            wait_for(BASE/(stage+".json"))
            collect(fixtures[stage],stage,cache,OUT,__file__)
            rs=records(stage,fixtures[stage],cfg)
            if stage=="screen" and not (OUT/"fable.txt").exists():
                subprocess.run([str(ROOT/".football/bin/python"),__file__,"--draft-only"],check=True)
            instruction=(OUT/"fable.txt").read_text().strip()+MENU_SUFFIX
            with ThreadPoolExecutor(4) as pool:keys=list(pool.map(lambda r:cache.choose(r["text"],instruction),rs))
            totals={k:Counter() for k in ("original","factual","coached")};changes=0;votes=0
            for r,k in zip(rs,keys,strict=True):
                changes+=k!=r["first"];votes+=k==r["alternative"]
                r["coached"]=k
                for policy,key in (("original",r["current"]),("factual",r["first"]),("coached",k)):
                    totals[policy].update(r["returns"][key])
            a,b,c=totals.values()
            good=bool(changes>=5 and c["ga"]<=min(a["ga"],b["ga"]) and c["gf"]-c["ga"]>=max(
                a["gf"]-a["ga"],b["gf"]-b["ga"]) and (c["ga"]<a["ga"] or c["box"]<a["box"] or c["won_within_3s"]>a["won_within_3s"]))
            reports[stage]=dict(n=len(rs),changed=changes,reference_choices=votes,totals=totals,passed=good)
            save(OUT/(stage+"-outcomes.json"),rs);save(OUT/(stage+"-results.json"),reports[stage])
            print(stage,reports[stage],flush=True)
        save(OUT/"decision.json",dict(groups=reports,advance=reports["second"]["passed"]))
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--draft-only"]:
        paths=groups()["screen"]
        draft(records("screen",paths,read(BASE/"model.json")),paths)
    elif sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);stage=sys.argv[3]
        rs=read(BASE/stage/p.name.replace("match-","seed-"))["records"]
        missing={r["tick"] for r in rs if r["chosen"]==r["tag"]["original"]}
        def consider(rows,i,key,cfg,previous=None):
            if previous or i in missing:return offer(rows,i,key,cfg,previous)
        reactive.HORIZON=200
        reactive.engine(p,stage,OUT,SYSTEM,consider,ongoing=True,model_path=BASE/"model.json",
                before_first_concession=False,observe_counter=True,intervention_key=lambda tag:tag["alternative"])
    else:main()
