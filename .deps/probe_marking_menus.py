"""Measure whether naming a runner actually changes Inkling's button on identical observations."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import subprocess

from branch_guard_receiver import CACHE,PARENT,PLAYERS,ROOT,SCENARIO
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache
from guard_receiver import GUIDE,marking_menu
from match_store import load_match,save
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX


if __name__=="__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    out=PLAYERS/"neutral-menus"
    out.mkdir(exist_ok=True)
    system=system_prompt(12,SCENARIO,1,GUIDE)+"\n"+SWITCH_RULES+MENU_SUFFIX
    cases=[]
    prompts=set()
    for p in sorted((PLAYERS/"full-matches/development/original").glob("match-*.json")):
        g=load_match(p)
        games={m:dict(g,features=dict(g["features"],marking_menu=dict(mode=m,system=system))) for m in ("neutral","matchups")}
        for i in range(len(g["decisions"])):
            a=marking_menu(games["neutral"],i)
            if not a:
                continue
            b=marking_menu(games["matchups"],i)
            assert list(a[1])==list(b[1]) and a[2]==b[2]
            left,right=a[0][1]["content"],b[0][1]["content"]
            prompts.update((left,right))
            cases.append(dict(seed=g["seed"],tick=i,usual=g["decisions"][i]["reply"],left=left,right=right,targets=b[2]["targets"]))
    cache=DecisionCache(CACHE,system,(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        seq=sorted(prompts)
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers=dict(zip(seq,pool.map(cache.choose,seq),strict=True))
    finally:
        cache.db.close()
    totals=Counter()
    changed_seeds=set()
    examples=[]
    for c in cases:
        a,b=answers[c["left"]],answers[c["right"]]
        changed=a!=b
        totals.update(cases=1,changed=changed,usual_changed=c["usual"]!=b,
                      chose_mark=b in c["targets"],changed_to_mark=changed and b in c["targets"])
        if changed:
            changed_seeds.add(c["seed"])
            if len(examples)<10:
                examples.append(dict(c,without_player=a,with_player=b))
    reacted=len(changed_seeds)>=3 and totals["changed_to_mark"]>=3
    save(out/"probe.json",dict(system=system,counts=totals,changed_matches=len(changed_seeds),reacted=reacted,examples=examples))
    print(totals,len(changed_seeds),reacted,flush=True)
    if reacted:
        subprocess.run([str(ROOT/".training/bin/python"),str(ROOT/".deps/test_box_and_return.py"),"neutral-marker"],cwd=ROOT,check=True)
