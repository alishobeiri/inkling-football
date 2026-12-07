"""Ask both coaches to revise a single pass decision using training-match final scores."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import sys

from dotenv import load_dotenv
from audit_pre_receipt_motion import groups
from coach_forward_lofts import wording
from collect_forward_pass_returns import OUT as EXTRA
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from evaluate_inkling import DecisionCache
from finish_forward_pass_returns import OUT as ROLLS
from match_store import load_match,save
from play_crowded_warning import read
from probe_pass_length_on_hard import sources
from qualify_coached_lofts import system as prior_system
from rank_passes_at_full_time import improves,metrics,outcomes
from sampling_protocol import MENU_SUFFIX

OUT=ROLLS/"coached-final-returns"


def draft():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(
        method="Give Astra and Fable twelve training contrasts selected evenly across benefit and harm to clean wins and goal margin. Include all 67 training opportunities in the aggregate. Compare the new tactical paragraph with the earlier coaches' 30-second paragraph. Both see identical geometry and identical buttons. Sample Inkling before opening the two held-out files of full-time outcomes. Measure decisions changed, clean wins, wins and goals on both cohorts."))
    if (OUT/"fable.txt").exists():return
    from football_loop import coach
    totals=read(ROLLS/"screen.json");counts=Counter();deltas=Counter();examples=[];games=[]
    for p in groups()["screen"]:
        rs=read(ROLLS/"screen"/p.name.replace("match-","seed-"))["records"]
        g=load_match(p) if rs else None
        for r in rs:
            a,b=outcomes(r["current"]),outcomes(r["loft"]);d=b-a
            group=("protects_clean" if d[3]>0 else "costs_clean" if d[3]<0 else "helps_margin" if d[0]>d[1]
                   else "hurts_margin" if d[0]<d[1] else "equal_margin")
            counts[group]+=1
            if deltas[group]>=3 or group=="equal_margin":continue
            deltas[group]+=1
            if len(games)<3 and (not games or games[-1]["seed"]!=g["seed"]):games.append(g)
            examples.append(dict(decision=wording(g["decisions"],r["tick"]),minute=int(r["tick"]*90/3000),
                                 carry_final=r["current"],loft_final=r["loft"],first_30_seconds=r["short"]))
    evidence=dict(totals=totals,counts=dict(counts),examples=examples)
    frozen_json(OUT/"evidence.json",evidence)
    request=("Give a single standalone tactical paragraph of at most 60 words about THIS decision only. "
             "Inkling chooses between 6 (carry straight) and h (a forward high pass). The screen reports current "
             "pressure, minimum clearance on the next five metres of the carry and a possible onside receiver's "
             "room. Both choices were replayed to the final whistle. Extra goals are valuable; protect clean wins "
             "and avoid extra concessions. Several forks start in one fixture, so outcomes are noisy. Use the "
             "contrast between safer and riskier forward passes. Do not infer a universal threshold from a few "
             "examples. Include both keys and no other buttons. Return just the instruction. "+json.dumps(evidence))
    (OUT/"fable.txt").write_text(coach(games,OUT,request).strip()+"\n")


def menu_system():
    paragraph=(OUT/"fable.txt").read_text().strip().split("\n\n",1)[0]
    assert "6" in paragraph and "h" in paragraph and len(paragraph.split())<=75,paragraph
    return "You control @ in our half. "+paragraph+MENU_SUFFIX


def choose(phase,paths):
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        def case(p):
            rs=[r for r in sources(p,phase) if r["chosen"]=="h"]
            if not rs:return []
            rows=load_match(p)["decisions"];cases=[]
            for r in rs:
                t=r["tick"];text=wording(rows,t)
                choices={name:cache.choose(text,system) for name,system in (("earlier",prior_system()),("revised",menu_system()))}
                assert all(v in ("6","h") for v in choices.values())
                cases.append(dict(seed=r["seed"],tick=t,**choices))
            return cases
        with ThreadPoolExecutor(5) as pool:return [r for rs in pool.map(case,paths) for r in rs]
    finally:cache.db.close()


def main():
    load_dotenv(ROOT/".env");draft()
    if "--draft" in sys.argv:return
    random_seeds=set(read(EXTRA/"design.json")["holdout"])
    for g,phase,paths in (("held","second",groups()["second"]),("replication","random",[p for p in groups()["random"] if p.name in random_seeds])):
        if "--replication-only" in sys.argv and g!="replication":continue
        keys=OUT/(g+"-replies.json")
        if not keys.is_file():save(keys,choose(phase,paths))
        if "--sample" in sys.argv:continue
        pairs={(r["seed"],r["tick"]):r for p in paths for r in read(ROLLS/phase/p.name.replace("match-","seed-"))["records"]}
        decisions=read(keys);records=[]
        assert len(decisions)==len(pairs)
        for v in decisions:
            r=pairs[v["seed"],v["tick"]];d=outcomes(r["loft"])-outcomes(r["current"])
            records.append(dict(seed=v["seed"],delta=d.tolist(),
                                loss_delta=int(r["short"]["read"]["own_half_loss"])-int(r["short"]["current"]["own_half_loss"])))
        a,b=[metrics(records,[r[k]=="h" for r in decisions]) for k in ("earlier","revised")]
        strict={k:b["change"][k]-a["change"][k] for k in b["change"]}
        changed=sum(r["earlier"]!=r["revised"] for r in decisions)
        passed=bool(improves(b) and changed>=3 and strict["goals_against"]<=0 and strict["clean_win"]>=0 and
                    strict["win"]>=0 and strict["goals_for"]-strict["goals_against"]>=0 and
                    (strict["clean_win"]>0 or strict["goals_against"]<0))
        save(OUT/(g+".json"),dict(previous=a,revised=b,changed=changed,difference=strict,passed=passed))
        print(g,strict,changed,passed,flush=True)


if __name__=="__main__":main()
