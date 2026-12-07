"""Check actual engine inputs and compare ranked menus on matching full medium games."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import re
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from action_availability import INDEX, distant_touch, held_buttons, inactive_buttons
from concession_risk import messages
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_analysis import score_totals
from match_store import load_match, save
from player_context import ACTION_KEYS
from test_concession_briefings import briefing, simulate

BASE=ROOT/"runs/tinker-imitation/concession-risk/clearance-heading/confirmation/usual"
OUT=ROOT/"runs/tinker-imitation/concession-risk/action-availability"
BUTTON=re.compile(r"\b([1-9plhsrxRtdD])=")
VARIANTS=("engine","distinct","reach")


def audit_inputs():
    counts=Counter()
    for path in sorted(BASE.glob("match-*.json")):
        g=load_match(path)
        counts["games"]+=1
        for row in g["decisions"]:
            s=row["state"]; k=row["reply"];counts["decisions"]+=1
            if k in inactive_buttons(s):counts["inactive_"+k]+=1
            if k in held_buttons(s):counts["repeat_"+k]+=1
            if k in ("l","h","p","s") and distant_touch(s):counts["distant_"+k]+=1
    save(OUT/"executed.json",counts)
    return counts


def audit_menu(seed):
    game=load_match(BASE/f"match-{seed}.json")
    cfg,answers=briefing("players-top20")
    cfg["decisions"]=game["decisions"]
    counts=Counter()
    for i,row in enumerate(game["decisions"]):
        s=row["state"]; a,b=messages(cfg,i)
        choices=BUTTON.findall(b["content"])
        assert len(choices)==2 and answers[a["content"]][b["content"]]==row["reply"]
        counts["decisions"]+=1
        inactive=inactive_buttons(s)
        duplicate=set(held_buttons(s))|{"5"}
        counts["menu_contains_inactive"]+=any(k in inactive for k in choices)
        counts["chosen_inactive"]+=row["reply"] in inactive
        counts["both_equivalent_to_hold"]+=all(k in duplicate or k in inactive and k in ("x","D","R") for k in choices)
        counts["menu_contains_distant_kick"]+=any(k in ("p","l","h","s") for k in choices) and distant_touch(s)
    return counts


def identical(a,b):
    return a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a)


def probe():
    counts=Counter()
    differences=[]
    for seed in range(8201,8205):
        g=load_match(BASE/f"match-{seed}.json")
        with simulator_slot(interactive=True):
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
            try:
                raw=env.reset()[0]
                for i,row in enumerate(g["decisions"]):
                    s=row["state"]
                    inactive=inactive_buttons(s)
                    candidates=[(k,"empty_release" if k in ("x","D","R") else "restart_"+k) for k in sorted(inactive)]
                    candidates.extend((k,"held_"+k) for k in held_buttons(s))
                    if i%11==0 or s["mode"]=="throw_in":
                        for k,kind in candidates:
                            if counts[kind]>=12:continue
                            if s["mode"]!="throw_in" and kind=="restart_t" and counts[kind]>=10:continue
                            if kind=="empty_release":kind+="_"+k
                            if counts[kind]>=12:continue
                            snap=env.get_state()
                            outputs=[]
                            for key in ("5",k):
                                env.set_state(snap)
                                raw0,_,done,_=env.step(INDEX[key])
                                branch=[raw0[0]]
                                # Delayed ball effects may first appear on a later native tick.
                                for j in range(1,5):
                                    if done:break
                                    raw0,_,done,_=env.step(INDEX[g["decisions"][i+j]["reply"]])
                                    branch.append(raw0[0])
                                outputs.append(branch)
                            env.set_state(snap);counts[kind]+=1
                            if not all(identical(x,y) for x,y in zip(*outputs)):
                                differences.append([seed,i,kind])
                    obs,_,done,_=env.step(INDEX[row["reply"]]);raw=obs[0]
                assert done and list(map(int,raw["score"]))==g["score"]
            finally:env.close()
        if all(counts[k]>=12 for k in ("restart_h","restart_s","held_r")):break
    save(OUT/"native-probe.json",dict(samples=counts,observable_differences=differences,horizon_ticks=5))
    print("Native probe",counts,differences,flush=True)


def play(job):
    stage,seed,policy=job;target=OUT/stage/policy/f"seed-{seed}.json"
    if target.exists():return json.loads(target.read_text())["score"]
    if policy=="usual" and stage=="screen":
        score=load_match(BASE/f"match-{seed}.json")["score"]
    else:
        cfg,answers=briefing("players-top20")
        if policy!="usual":cfg["features"]["action_availability"]=policy
        score=simulate(seed,cfg,answers,messages)
    save(target,dict(seed=seed,score=score,frames=3001))
    return score


def matches():
    stages={"screen":list(range(8201,8213)),"confirmation":list(range(9111,9131))}
    save(OUT/"design.json",dict(seeds=stages,screen_variants=VARIANTS,
         rule="Compare all three menus on twelve previously logged medium seeds. Compare the best available variant against usual on twenty unused paired seeds. Order by clean wins, fewer concessions, wins, goals scored. Every native action comes from the unchanged hosted checkpoint's exact system and observation reply."))
    variants=["usual",*VARIANTS]
    for stage,seeds in stages.items():
        for v in variants:(OUT/stage/v).mkdir(parents=True,exist_ok=True)
        jobs=[(stage,s,v) for s in seeds for v in variants]
        with ProcessPoolExecutor(max_workers=4) as pool:results=list(pool.map(play,jobs))
        scores={v:score_totals([rs for (_,_,k),rs in zip(jobs,results) if k==v]) for v in variants}
        print(stage,scores,flush=True);save(OUT/f"{stage}.json",scores)
        def quality(v):
            t=scores[v];return t["clean_wins"],-t["goals_against"],t["wins"],t["goals_for"]
        if stage=="screen":variants=["usual",max(VARIANTS,key=quality)]


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    if "--audit" in sys.argv:
        print(audit_inputs(),flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:totals=sum(pool.map(audit_menu,range(8201,8207)),Counter())
        save(OUT/"menus.json",dict(seeds=list(range(8201,8207)),counts=totals))
        print("Menus",totals,flush=True);probe()
    else:matches()
