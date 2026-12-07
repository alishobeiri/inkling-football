"""Evaluate the two coaches' high-press choices on paired native outcomes, then frozen backward passes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from math import dist

from branch_guard_receiver import CACHE,PARENT,ROOT,SCENARIO,groups
from branch_high_press import OUT
from defensive_intent import GUIDE
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from phase_controls import keys_for,options
from player_context import system_prompt
from pressure_controls import PRESSURE_RULES
from sampling_protocol import MENU_SUFFIX
from tactical_context import lane_gap,xy


def describe(s,r):
    ball=xy(s["ball"])
    helper=r["helper"]
    active=s["active"]
    ours={i:xy(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if i and on}
    others=[p for i,p in ours.items() if i not in (active,helper)]
    their={i:xy(p) for i,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if i and on}
    owner=s["possession"][1]
    sole=any(dist(p,ours[helper])*54.4<4.5 and min(dist(p,q) for q in others+[ours[active]])*54.4>6
             and dist(p,ball)>dist(p,ours[helper]) for i,p in their.items() if i!=owner)
    open_exit=any(p[0]<ball[0]-.07 and dist(ball,p)*54.4<25 and lane_gap(ball,p,others)*54.4>3
                  for i,p in their.items() if i not in (owner,r["outlet"]))
    vx=s["theirs_direction"][owner][0]*54.4
    travel="toward midfield" if vx<-.15 else "toward their own goal" if vx>.15 else "sideways or slow"
    return (f"Their {r['trigger']}. Carrier moving {travel}. Helper {'within 5 m' if dist(ours[helper],ball)*54.4<=5 else '5 to 10 m away'}. "
            f"{'Helper alone guards another runner' if sole else 'Another runner does not depend on the helper'}. "
            f"{'Another forward exit is open' if open_exit else 'Other forward exits covered'}. ")


def run(stage,files,systems,cache,chosen):
    cases=[]
    for path in files:
        replays=json.loads((OUT/stage/path.name.replace("match-","seed-")).read_text())["records"]
        if not replays:
            continue
        g=load_match(path)
        keys=keys_for(*options(g["features"]))
        for r in replays:
            # A backward pass is the sole prospective scoring signal carried to independent verification.
            if r["trigger"]!="back pass":
                continue
            row=g["decisions"][r["tick"]]
            normal,screen=row["reply"],r["screen"]
            actions={normal:keys[normal].replace("_"," ")+" on the usual line"}
            branches={normal:"usual","b":"commit"}
            if screen!=normal:
                actions[screen]="screen the outlet yourself"
                branches[screen]="screen"
            else:
                assert r["outcomes"]["screen"]==r["outcomes"]["usual"]
                actions[normal]+=" and screen the outlet"
            actions["b"]="call help to press while you screen"
            order=list(actions)
            if (r["tick"]+g["seed"])%2:
                order.reverse()
            prompt=describe(row["state"],r)+" | ".join(f"{k}={actions[k]}" for k in order)
            cases.append((prompt,branches,r["outcomes"]))
    jobs=sorted({(name,p) for p,_,_ in cases for name in chosen})
    def decide(j):
        name,p=j
        return cache.choose(p,systems[name])
    with ThreadPoolExecutor(max_workers=6) as pool:
        answers=dict(zip(jobs,pool.map(decide,jobs),strict=True))
    totals={}
    for name in ("usual","always",*chosen):
        c=Counter()
        for p,branches,outcomes in cases:
            m="usual" if name=="usual" else "commit" if name=="always" else branches[answers[name,p]]
            c.update(n=1,call=m=="commit",**outcomes[m])
        totals[name]=c
    return totals


if __name__=="__main__":
    folder=OUT.parent/"coaching"
    systems={}
    for name in ("uncoached","astra","fable"):
        guide=GUIDE if name=="uncoached" else (folder/f"{name}.txt").read_text().strip()
        systems[name]="\n".join((system_prompt(12,SCENARIO,1,guide),PRESSURE_RULES,SWITCH_RULES))+MENU_SUFFIX
    save(folder/"press-read-design.json",dict(systems=systems,
         rule="Assess each coach on backward receptions only. Compare with original play, always calling help, "
              "and uncoached Inkling. Require a selective press, at least as many goals scored, no extra goals "
              "against or escapes beyond midfield, and a strict improvement in a goal total or high regains "
              "against usual play. Repeat any passing prompt on the separate group."))
    sets=groups()
    chosen=list(systems)
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for stage,files in (("development",sets["train"][:40]),("backpass-confirmation",sets["test"])):
            result=run(stage,files,systems,cache,chosen)
            b=result["usual"]
            winners=[m for m in chosen if m!="uncoached" and 0<result[m]["call"]<result[m]["n"]
                     and all(result[m]["gf"]>=v["gf"] and result[m]["ga"]<=v["ga"] and result[m]["escape"]<=v["escape"]
                             for v in (b,result["always"],result["uncoached"]))
                     and (result[m]["gf"]>b["gf"] or result[m]["ga"]<b["ga"] or result[m]["high_regain"]>b["high_regain"])]
            save(folder/("press-read-"+stage+".json"),dict(results=result,eligible=winners))
            print(stage,result,winners,flush=True)
            if not winners:
                break
            chosen=["uncoached",*winners]
    finally:
        cache.db.close()
