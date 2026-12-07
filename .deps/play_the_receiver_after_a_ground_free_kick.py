"""Compare the same free-kick buttons while Inkling sees and plays the resulting twelve seconds."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from branch_return_run import collect
from choose_the_ground_restart import opening
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from first_defender_at_loss import reconsider as after_loss
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import CACHE,check,read,signature,verified_game
from lead_contact_policy import decide
from match_store import save
from reassess_speed_after_braking import reconsider as speed
from replay_the_ground_restart import OUT as FIXED,WINDOW,outcomes
from sampling_protocol import defense_sampler,policy_id
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path
from wide_delivery import reconsider as defend_cross


OUT=FIXED/"reacting-receiver"


def live_button(game,t,choose):
    key=decide(game,t,choose)
    key=after_loss(game,t,defend_cross(game,t,key,choose),choose)
    game["decisions"][t]["reply"]=key
    return speed(game,t,key,choose)


def fork(env,raw,api,log,game,t,keys,ids,choose,original):
    from football_loop import state
    snap=env.get_state()
    live=deepcopy(game)
    fs=live["features"]
    view=live["view"]
    buttons=[]
    future=[]
    check(api.football_audit_open(bytes(log))==0,"Cannot record reacting free kick")
    try:
        for step in range(WINDOW):
            if step:
                live["decisions"].append(dict(frame=t+step,state=state(raw,view,fs)))
                key=live_button(live,t+step,choose)
            else:
                key="p"
            live["decisions"][-1].update(reply=key,action=keys[key])
            api.football_audit_step(step)
            raw=env.step(ids[keys[key]])[0][0]
            buttons.append(key)
            future.append(state(raw,view,fs))
    finally:
        api.football_audit_open(None)
    contacts=physical_log(log.read_text().splitlines())
    # Verify the complete altered trajectory and its contacts with the saved checkpoint.
    env.set_state(snap)
    check(api.football_audit_open(bytes(log))==0,"Cannot verify reacting free kick")
    try:
        for i,k in enumerate(buttons):
            api.football_audit_step(i)
            check(state(env.step(ids[keys[k]])[0][0],view,fs)==future[i],"Reacting free-kick state did not repeat")
    finally:
        api.football_audit_open(None)
    check(physical_log(log.read_text().splitlines())==contacts,"Reacting physical kicks did not repeat")
    env.set_state(snap)
    return dict(**outcomes(game["decisions"][t]["state"],future,contacts),tape="".join(buttons),
                first_followup_change=next((i for i in range(1,WINDOW) if buttons[i]!=original[i]),None),
                changed_followup_inputs=sum(k!=b for k,b in zip(buttons[1:],original[1:],strict=True)),
                end_hash=state_hash(future[-1]))


def engine(path,group):
    src=FIXED/group/path.name
    trace=trace_path(group,path)
    reference=read(src)
    stamp=signature(trace)
    check(reference["source"]==stamp,"Free-kick branches came from a different sprint player")
    events={e["tick"]:e for e in reference["events"]}
    records=[]
    if events:
        api=observer()
        from football_loop import state
        d=load(trace)
        g=verified_game(path.parent,d["seed"])
        first=d["changes"][0]["tick"] if d["changes"] else len(d["tape"])
        fs,view=g["features"],g["view"]
        cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        history=[]
        game=dict(g,decisions=history)
        with ExitStack() as slots,sqlite3.connect(f"file:{CACHE}?mode=ro",uri=True) as db,TemporaryDirectory() as temp:
            def acquire():
                slots.enter_context(simulator_slot(interactive=True))
            @lru_cache(maxsize=8192)
            def ask(system,text):
                identity=policy_id(defense_sampler(fs,system,cp),system)
                entry=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(identity,text)).fetchone()
                if entry:
                    return json.loads(entry[0])["key"]
                slots.close()
                print(json.dumps([system,text]),flush=True)
                key=json.loads(input())
                acquire()
                return key
            def choose(prompt):
                return ask(prompt[0]["content"],prompt[1]["content"])
            acquire()
            env,keys,ids=setup(g,path)
            try:
                log=Path(temp)/"kicks"
                raw=env.reset()[0]
                for t in range(max(events)+WINDOW):
                    if t and t%150==0:
                        slots.close()
                        acquire()
                    s=state(raw,view,fs)
                    check(s==d["states"][t],"Different state before the original free-kick decision")
                    if t<=first:
                        row=dict(g["decisions"][t])
                        history.append(row)
                        key=speed(game,t,row["reply"],choose)
                    else:
                        row=dict(frame=t,state=s)
                        history.append(row)
                        key=live_button(game,t,choose)
                    check(key==d["tape"][t],"Sprint policy did not reproduce its original choice")
                    row.update(action=keys[key],reply=key)
                    if t in events:
                        e=events[t]
                        check(key=="h" and opening(history,t,key)["menu"]==e["menu"],"Different free-kick offer")
                        reaction=fork(env,raw,api,log,game,t,keys,ids,choose,d["tape"][t:t+WINDOW])
                        records.append(dict(seed=d["seed"],tick=t,usual=e["arms"]["usual"],fixed=e["arms"]["ground"],
                             reacting=reaction,menu=e["menu"],forward=e["forward"],outlet=e["outlet"],
                             score=s["score"],time_left=s["steps_left"]))
                    raw=env.step(ids[keys[key]])[0][0]
                check(state(raw,view,fs)==d["states"][max(events)+WINDOW],"Restart altered the original match")
            finally:
                env.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(seed=reference["seed"],trace=stamp,source=signature(src),records=records))


def summarize(events):
    arms={}
    for name in ("usual","fixed","reacting"):
        c=Counter()
        for e in events:
            a=e[name]
            c.update({k:a[k] for k in ("lost_before_secured","secured","scored","conceded")})
            c.update(kicked=int(a["kick"] is not None),ground=int(a["kick"]==4),space_outlet=int(a["target"]==e["outlet"]))
        arms[name]=dict(c)
    return dict(positions=len(events),regenerated_decisions=WINDOW*len(events),
        different_followup=sum(e["reacting"]["first_followup_change"] is not None for e in events),arms=arms)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(implementation=signature(Path(__file__)),source=signature(FIXED/"design.json"),
        method="Use every previously registered free-kick offer on both development cohorts. Reconstruct the "
        "entire sprint player's history, verify its usual buttons and states through twelve seconds after the "
        "last offer, change only the first button from loft to ground, and let the same hosted policy choose "
        "each of the next 119 actions from its new state. Independently reproduce all 120 altered native states "
        "and the kick log. Compare actual recipient, secure control before loss, goals and next-action changes "
        "with the original lob and ground pass followed by the old tape. No fresh qualification fixtures."))
    for group,fixtures in read(TRACES/"design.json")["fixtures"].items():
        paths=[Path(p) for p in fixtures]
        (OUT/group).mkdir(exist_ok=True)
        pending=list(paths)
        cache=cached_player(paths[0].parent)
        try:
            while pending:
                ready=[p for p in pending if (FIXED/group/p.name).is_file()]
                if not ready:
                    sleep(5)
                    continue
                collect(ready,group,cache,OUT,__file__)
                pending=[p for p in pending if p not in ready]
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        records=[]
        for p in paths:
            packet=read(OUT/group/p.name.replace("match-","seed-"))
            check(packet["source"]==signature(FIXED/group/p.name) and packet["trace"]==signature(trace_path(group,p)),
                  "Reacting free-kick packet source changed")
            records.extend(packet["records"])
        r=dict(matches=len(paths),**summarize(records))
        save(OUT/(group+"-result.json"),r)
        print(group,r,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
