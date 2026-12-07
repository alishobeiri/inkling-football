"""Replay the clearance and a pass aimed before or after the kick on the same native first touch."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from audit_running_balls import fixtures as archive
from branch_box_approach import groups
from branch_return_run import collect
from clearance_release import briefing, outlet
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from passing_targets import held_key
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from sampling_protocol import policy_id
from test_restart_flight import CACHE,ROOT,SCENARIO
from verify_switch_pressure import PARENT

EXPERIMENT=ROOT/"runs/tinker-imitation/concession-risk/clear-or-recycle"
OUT=EXPERIMENT/"same-position"
HORIZON=120
MODES=("original","pass_first","aim_first","wide_loft","release")


def starts(game, group):
    rows=game["decisions"]
    found={}
    last=None
    for i,r in enumerate(rows[:-HORIZON]):
        s=r["state"]
        n=s["active"]
        if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:
            last=None
            continue
        if last!=n:
            examined=False
            last=n
        if examined or s["ball"][0]>=-.08:
            continue
        if group=="observed":
            if r["reply"]!="p":
                continue
            cue=briefing(game,i)
            if not cue or cue[2]["phase"]!="pass":
                continue
        elif r["reply"]!="s":
            continue
        found[i]=outlet(s,rows[i-1]["state"] if i else None)
        # The observed set contains every actual pass, including repeat button inputs.
        examined=group!="observed"
    return found


def scheduled(mode,age,head,initial,now):
    if now["score"]!=initial["score"] or now["possession"]!=initial["possession"] or now["active"]!=initial["active"] or now["mode"]!="normal":
        return None
    if mode=="release":
        return "s" if age==0 else "5" if age<=4 else None
    if mode=="wide_loft":
        head="9" if initial["ball"][1]<0 else "3"
    before=0 if mode=="pass_first" or held_key(initial)==head else 2
    if age==before:
        return "h" if mode=="wide_loft" else "p"
    if age<=before+7:
        return "5" if held_key(now)==head else head
    return None


def engine(path,group):
    from football_loop import football,state
    game=load_match(path)
    rows,cfg=game["decisions"],game["features"]
    candidates=starts(game,group)
    study=[]
    cp=(PARENT/"sampler-checkpoint.txt").read_text().strip()
    assert (path.parent/"sampler-checkpoint.txt").read_text().strip()==cp
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def button(system,obs):
        record=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),obs)).fetchone()
        if record:
            return json.loads(record[0])["key"]
        print(json.dumps([system,obs]),flush=True)
        return json.loads(input())
    name,ids,_=native_controls(*options(cfg))
    actions=keys_for(*options(cfg))
    parent=dict(game,features={k:v for k,v in cfg.items() if k!="clearance_release"})
    if candidates:
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=game["seed"],episode_number=game["seed"]%2,action_set=name,
                render_resolution_x=960,render_resolution_y=540))
            try:
                obs=env.reset()[0]
                for i,row in enumerate(rows):
                    if i in candidates:
                        snap=env.get_state()
                        initial=state(obs,12,cfg)
                        assert initial==row["state"]
                        target=candidates[i]
                        head,receiver=(target[1],target[2]) if target else (None,None)
                        outcomes={}
                        for mode in MODES:
                            if mode in ("pass_first","aim_first") and not target:
                                continue
                            env.set_state(snap)
                            s=initial
                            trail=rows[max(0,i-90):i].copy()
                            first=None
                            left=None
                            plan=True
                            for j in range(HORIZON):
                                if mode=="original":
                                    k=rows[i+j]["reply"]
                                else:
                                    trail.append(dict(state=s,frame=i+j))
                                    k=scheduled(mode,j,head,initial,s) if plan else None
                                    if k is None:
                                        plan=False
                                        a,b=messages_at(dict(parent,decisions=trail),len(trail)-1)
                                        k=button(a["content"],b["content"])
                                    trail[-1].update(reply=k,action=actions[k])
                                ob,_,done,_=env.step(ids[actions[k]])
                                assert not done
                                s=state(ob[0],12,cfg)
                                if mode=="original":
                                    assert s==rows[i+j+1]["state"]
                                if left is None and s["possession"]!=initial["possession"]:
                                    left=j+1
                                if first is None and j<40:
                                    side,n=s["possession"]
                                    if s["mode"]!="normal" or s["score"]!=initial["score"]:
                                        first="stoppage"
                                    elif side==1:
                                        first="opponent"
                                    elif side==0 and n!=initial["active"]:
                                        first=n
                            outcomes[mode]=dict(first=first,left=left,gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1])
                        study.append(dict(seed=game["seed"],tick=i,receiver=receiver,head=head,held=held_key(initial),outcomes=outcomes))
                        env.set_state(snap)
                    obs=env.step(ids[row["action"]])[0][0]
                assert state(obs,12,cfg)==game["final_state"]
            finally:
                env.close()
    db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=study))


def tally(cases,mode):
    counts=Counter()
    for c in cases:
        o=c["outcomes"][mode]
        counts.update(positions=1,teammate=isinstance(o["first"],int),intercepted=o["first"]=="opponent",
                      intended=c["receiver"] is not None and o["first"]==c["receiver"],gf=o["gf"],ga=o["ga"])
    return counts


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    inputs={"observed":sorted((EXPERIMENT/"confirmation/recycle").glob("match-*.json")),
            "selection":archive(), "reserved":groups()["test"]}
    assert len({p.name for paths in inputs.values() for p in paths})==sum(map(len,inputs.values()))
    save(OUT/"design.json",dict(sets={k:[str(p) for p in a] for k,a in inputs.items()},ticks=HORIZON,method=
        "Replay the observed returns, then the first deep shot of each outfield possession on 160 other matches. "
        "Compare kicking then aiming, setting direction for two ticks then kicking, a wide loft, or a single shoot tap. "
        "Resume the original hosted policy as soon as the scripted diagnostic ends. Compare twelve-second goals. "
        "Separate occasions with and without a safe target before choosing a response. Require more intended "
        "receipts for a short-passing plan, fewer concessions, no scoring regression, and at least eight cases. "
        "Confirm the same subset and response on 60 other fixtures before any new full-game test."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    selected=[]
    try:
        for stage,paths in inputs.items():
            cases=collect(paths,stage,cache,OUT,__file__)
            reports={}
            for group in ("target","no_target"):
                subset=[c for c in cases if (c["receiver"] is not None)==(group=="target")]
                modes=MODES if group=="target" else ("original","wide_loft","release")
                reports[group]={m:tally(subset,m) for m in modes}
            save(OUT/(stage+".json"),reports)
            print(stage,reports,flush=True)
            if stage=="observed":
                assert reports["target"]["original"]["positions"]==11
                continue
            valid=[]
            for group,values in reports.items():
                b=values["original"]
                for mode,v in values.items():
                    if (mode!="original" and v["positions"]>=8 and v["ga"]<b["ga"] and v["gf"]>=b["gf"]
                            and (mode not in ("aim_first","pass_first") or v["intended"]>b["intended"])):
                        valid.append((group,mode))
            selected=valid if stage=="selection" else [pair for pair in selected if pair in valid]
            if not selected:
                save(OUT/"decision.json",dict(stopped=stage))
                return
        save(OUT/"decision.json",dict(validated=selected))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
