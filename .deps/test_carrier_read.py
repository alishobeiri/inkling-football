"""Compare Inkling's read of a close dribble using tactical labels or measured motion."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import sys

import numpy as np

from branch_box_approach import CACHE,PARENT,ROOT,SCENARIO,cohort,groups
from carrier_turn import briefing
from compare_duel_neighbors import table
from evaluate_inkling import DecisionCache
from learn_carrier_turn import OUT as TURNS
from match_store import load_match,save
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from audit_running_balls import fixtures as archives

OUT=TURNS/"read-the-run"
GUIDE=("You control @. Our goal is left. Choose a single first step against a dribbler near the box. "
       "Look at where the carrier will be as you turn. Cover the route to goal if you cannot reach the ball. "
       "Similar past replays give an estimate for one direction. Make the decision from this play.")
SYSTEM=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX
FIELD_SYSTEM=system_prompt(12,SCENARIO,1,
    "You control @. Our goal is left, and positive y points down the pitch. You are defending an opponent "
    "who is carrying toward our box. Read their run and your own momentum. Avoid stepping out if you can "
    "cover the shooting lane. Select a single displayed native button for this moment.")+MENU_SUFFIX


def measure(paths,group,style,dataset,cache,system=SYSTEM):
    xs=[]
    for p in paths:
        found=json.loads((TURNS/group/p.name.replace("match-","seed-")).read_text())["records"]
        if not found:
            continue
        g=load_match(p)
        g["features"]=dict(g["features"],carrier_turn=dict(dataset,style=style,system=system))
        for c in found:
            cue=briefing(g,c["tick"])
            xs.append((c,cue))
    with ThreadPoolExecutor(max_workers=5) as pool:
        inputs=sorted({q[0] for _,q in xs if q})
        answers=dict(zip(inputs,pool.map(lambda s:cache.choose(s,system),inputs)))
    r=dict(cases=len(xs),offered=0,changed=0,gf=0,ga=0,parent_gf=0,parent_ga=0,attack=0,parent_attack=0)
    for c,q in xs:
        mode="usual"
        if q:
            key=answers[q[0]]
            assert key in q[1]
            r["offered"]+=1
            r["changed"]+=key!=c["observed"]
            mode=key
        baseline,v=c["outcomes"]["usual"],c["outcomes"][mode]
        r["gf"]+=v["gf"]
        r["ga"]+=v["ga"]
        r["attack"]+=v["original_attack_goal"]
        r["parent_gf"]+=baseline["gf"]
        r["parent_ga"]+=baseline["ga"]
        r["parent_attack"]+=baseline["original_attack_goal"]
    return r


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    effects="--consequences" in sys.argv
    output=OUT/"button-consequences" if effects else OUT
    output.mkdir(exist_ok=True)
    all_paths=archives()
    # Fixed split by seed. Examples used to write the replay estimate never include a test fixture.
    ordered=sorted(all_paths,key=lambda p:int(p.stem.split("-")[-1]))
    select=ordered[1::4] if effects else ordered[::4]
    train=[p for p in ordered if p not in select]
    validation=groups()["test"]
    assert len(train)==120 and len(select)==40 and len(validation)==60
    assert len({p.name for p in train+select+validation})==220
    save(output/"design.json",dict(fit=[p.stem for p in train],select=[p.stem for p in select],validate=[p.stem for p in validation],
         method="Show the normal movement choice, stepping toward the runner, covering goal-side and the "
                "direction favored by 16 similar training duels. The first study compares tactical labels with "
                "added motion. The consequences study removes all recommendation labels and compares directions "
                "alone with their measured outcomes in the same 24 similar training duels. Only hosted Inkling picks the button. Select on forty "
                "complete fixtures and validate on sixty untouched fixtures with at least eight deviations, "
                "no scoring or concession regression and a strict improvement in at least one goal total."))
    rows=[c for p in train for c in json.loads((TURNS/"train"/p.name.replace("match-","seed-")).read_text())["records"]]
    path=output/"training-duels.npz"
    if not path.is_file():
        evidence=table(rows)
        if effects:
            from carrier_turn import comparable,MIRROR
            from tactical_context import KEYS
            outcomes=[[r["outcomes"][k if comparable(r["motion"])[1]==1 else MIRROR[k]] for k in KEYS] for r in rows]
            evidence["against"]=np.array([[o["ga"] for o in col] for col in outcomes])
            evidence["recovered"]=np.array([[(o["regain"] or 101)<=30 for o in col] for col in outcomes])
        np.savez_compressed(path,**evidence)
    data=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path.read_bytes()).hexdigest())
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    styles=("neutral","outcomes") if effects else ("tactics","motion")
    system=FIELD_SYSTEM if effects else SYSTEM
    try:
        for stage,paths,group in (("selection",select,"train"),("reserved",validation,"test")):
            if stage=="reserved":
                cohort(paths,group,cache,turns=True)
            results={s:measure(paths,group,s,data,cache,system) for s in styles}
            save(output/(stage+".json"),results)
            print(stage,results,flush=True)
            valid=[s for s,r in results.items() if r["changed"]>=8 and r["ga"]<=r["parent_ga"] and r["gf"]>=r["parent_gf"]
                   and (r["ga"]<r["parent_ga"] or r["gf"]>r["parent_gf"])]
            if not valid:
                save(output/"decision.json",dict(stopped=stage))
                return
            best=max(valid,key=lambda s:(-results[s]["ga"],results[s]["gf"]))
            styles=(best,)
        save(output/"decision.json",dict(advance=True,config=dict(data,style=best,system=system)))
    finally:
        cache.db.close()


if __name__=="__main__":
    main()
