"""Check which tactic Inkling chooses when marking and pressing are simultaneously available."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from branch_guard_receiver import CACHE,PARENT,ROOT,SCENARIO
from defensive_intent import GUIDE
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache
from mark_or_press import briefing
from match_store import load_match,save
from phase_controls import prompt_keys
from player_context import system_prompt
from pressure_controls import PRESSURE_RULES
from sampling_protocol import MENU_SUFFIX,displayed_keys
from test_defensive_intent import OUT


if __name__=="__main__":
    folder=OUT/"simultaneous-choices"
    folder.mkdir(exist_ok=True)
    systems={}
    for name in ("original_guide","astra","fable"):
        guide=GUIDE if name=="original_guide" else (OUT/"coaching"/f"{name}.txt").read_text().strip()
        systems[name]="\n".join((system_prompt(12,SCENARIO,1,guide),PRESSURE_RULES,SWITCH_RULES))+MENU_SUFFIX
    save(folder/"probe-design.json",dict(source=str(PARENT),systems=systems,
         method="Use the same observed position for every prompt. Take the first midfield/defensive situation per "
                "two seconds with a reachable carrier and a reachable runner actively heading toward goal. "
                "Give Inkling one-token choices to press, track the named runner or protect the inside line. "
                "Report counts and contrasting choices. These are sampled decisions, not simulated results."))
    cases=[]
    for path in sorted(PARENT.glob("match-*.json")):
        g=load_match(path)
        last=-20
        for i,r in enumerate(g["decisions"]):
            if i-last<20:
                continue
            c=briefing(g,i)
            if not c or not isinstance(c[2],dict) or "c" not in c[1]:
                continue
            f=c[2]
            assert set(displayed_keys(c[0],prompt_keys(systems["astra"])))==set(c[1])
            cases.append(dict(seed=g["seed"],tick=i,text=c[0],facts=f,actions={}))
            last=i
    jobs=sorted({(n,c["text"]) for c in cases for n in systems})
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        def choose(job):
            n,p=job
            return cache.choose(p,systems[n])
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers=dict(zip(jobs,pool.map(choose,jobs),strict=True))
    finally:
        cache.db.close()
    counts={n:Counter() for n in systems}
    for c in cases:
        f=c["facts"]
        for n in systems:
            key=answers[n,c["text"]]
            decision=("press" if key=="c" else "track_and_screen" if key==f["mark"]==f["shape"]
                      else "track" if key==f["mark"] else "screen")
            counts[n][decision]+=1
            c["actions"][n]=dict(key=key,decision=decision)
    save(folder/"probe.json",dict(counts=counts,cases=cases))
    print(len(cases),counts,flush=True)
