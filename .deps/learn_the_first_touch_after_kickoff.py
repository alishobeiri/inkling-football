"""Replay the first controlled touch after a centre restart with responsive Inkling follow-ups."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from math import dist
from pathlib import Path
import json
import select
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from first_defender_at_loss import reconsider as after_loss
from hard_evals import CACHE, check, identity, read, signature, verified_game
from lead_contact_policy import decide
from match_store import save
from passing_reward import passing_stats
from replay_box_entry_choices import PARENT, fixtures
from sampling_protocol import defense_sampler, policy_id
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction
from test_counterattack_outlet_context import cached_player
from wide_delivery import reconsider as defend_cross


OUT = PARENT/"first-touch-after-centre-restart"
HORIZON = 150


def restart(memory,tick,s):
    score = tuple(s["score"])
    if score!=memory.get("score"):
        memory["score"]=score
        memory["start"]=tick if not score[1] and dist(metres(s["ball"]),(0,0))<1 else None
    start = memory.get("start")
    if start is None:
        return
    if tick-start>18 or s["mode"] not in ("normal","kickoff"):
        memory["start"]=None
        return
    side,shirt=s["possession"]
    if side<0:
        return
    memory["start"]=None
    if not s["active"] or not shirt or (side==0 and shirt!=s["active"]):
        return
    if dist(metres(s["ball"]),(0,0))>7:
        return
    return ("our" if side==0 else "their")+(" opening touch" if start==0 else " restart after our goal")


def choices(s,usual):
    side,shirt=s["possession"]
    n=s["active"]
    if side==0:
        return dict(usual=usual,short="p",carry="6")
    # Compare a tackle only while the ball is within reach; otherwise retain the usual action for this arm.
    close=dist(metres(s["ours"][n]),metres(s["ball"]))<=3
    touch=projected(s,"theirs",shirt,3)
    actor=projected(s,"ours",n,1)
    meet=direction((touch[0]/54.4,touch[1]/54.4),(actor[0]/54.4,actor[1]/54.4))
    return dict(usual=usual,meet=meet,tackle="t" if close else usual)


def card_state(raw):
    return tuple(map(int,raw["left_team_yellow_card"])),tuple(map(int,raw["left_team_active"]))


def measures(states, tape, keys, cards_before, cards_after):
    start,end=states[0],states[-1]
    lineup=[dict(frame=i,state=s,action=keys[k]) for i,(s,k) in enumerate(zip(states[:-1],tape,strict=True))]
    passes=passing_stats(dict(frames=len(tape),decisions=lineup,final_state=end))
    controlled=third=0
    first_regain=None
    own_streak=0
    original_play=True
    for i,s in enumerate(states[1:],1):
        normal=s["mode"]=="normal"
        own=normal and s["possession"][0]==0
        controlled+=own
        third+=own and s["ball"][0]>=1/3
        original_play=original_play and normal and s["score"]==start["score"]
        own_streak=own_streak+1 if original_play and own else 0
        if first_regain is None and own_streak==3:
            first_regain=i
    yellow=sum(now and not old for old,now in zip(cards_before[0],cards_after[0],strict=True))
    red=sum(old and not now for old,now in zip(cards_before[1],cards_after[1],strict=True))
    return dict(gf=end["score"][0]-start["score"][0],ga=end["score"][1]-start["score"][1],
                own_ticks=int(controlled),attacking_third_ticks=int(third),regained_by_5s=first_regain is not None and first_regain<=50,
                first_secure_control=first_regain,completed_passes=passes["completed"],progressive_passes=passes["progressive"],
                one_twos=passes["advancing_one_twos"],yellow=int(yellow),red=int(red))


def engine(path,group):
    from football_loop import state
    seed=int(path.stem[6:])
    game=verified_game(path.parent,seed)
    rows,fs=game["decisions"],game["features"]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    memo={}
    entries={t:kind for t,r in enumerate(rows[:len(rows)-HORIZON+1]) if (kind:=restart(memo,t,r["state"]))}
    records=[]
    if entries:
        with ExitStack() as slots, sqlite3.connect(f"file:{CACHE}?mode=ro",uri=True) as db:
            slots.enter_context(simulator_slot())
            env,keys,ids=setup(game,path)
            @lru_cache(maxsize=8192)
            def ask(system,text):
                pid=policy_id(defense_sampler(fs,system,cp),system)
                hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(pid,text)).fetchone()
                if hit:
                    return json.loads(hit[0])["key"]
                print(json.dumps([system,text]),flush=True)
                if not select.select([sys.stdin],[],[],.01)[0]:
                    slots.close()
                    key=json.loads(input())
                    slots.enter_context(simulator_slot(interactive=True))
                    return key
                return json.loads(input())
            def choose(messages):
                return ask(messages[0]["content"],messages[1]["content"])
            try:
                raw=env.reset()[0]
                for t in range(max(entries)+1):
                    base=rows[t]
                    if t in entries:
                        s=base["state"]
                        check(state(raw,12,fs)==s,"Different centre restart")
                        snap=env.get_state()
                        before=card_state(raw)
                        moves=choices(s,base["reply"])
                        completed={}
                        for key in dict.fromkeys(moves.values()):
                            env.set_state(snap)
                            history=list(rows[:t])
                            live=dict(game,decisions=history)
                            states=[s]
                            tape=[]
                            for j in range(t,t+HORIZON):
                                row=dict(frame=j,state=states[-1])
                                history.append(row)
                                if j==t:
                                    action=key
                                elif key==base["reply"]:
                                    action=rows[j]["reply"]
                                else:
                                    action=decide(live,j,choose)
                                    action=after_loss(live,j,defend_cross(live,j,action,choose),choose)
                                row.update(reply=action,action=keys[action])
                                obs=env.step(ids[keys[action]])[0][0]
                                states.append(state(obs,12,fs))
                                tape.append(action)
                            after=card_state(obs)
                            if key==base["reply"]:
                                exact=[r["state"] for r in rows[t+1:t+HORIZON+1]]
                                if len(exact)<HORIZON:
                                    exact.append(game["final_state"])
                                check(states[1:]==exact,"Original restart failed native verification")
                            else:
                                env.set_state(snap)
                                for action,expected in zip(tape,states[1:],strict=True):
                                    obs=env.step(ids[keys[action]])[0][0]
                                    check(state(obs,12,fs)==expected,"Responsive restart replay changed")
                                check(card_state(obs)==after,"Different discipline after replay")
                            completed[key]=dict(key=key,buttons="".join(tape),end=state_hash(states[-1]),
                                                outcomes=measures(states,tape,keys,before,after))
                        records.append(dict(seed=seed,tick=t,kind=entries[t],source=signature(path),
                            arms={k:completed[v] for k,v in moves.items()}))
                        env.set_state(snap)
                    raw=env.step(ids[keys[base["reply"]]])[0][0]
            finally:
                env.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=records))


def summary(records):
    counts=defaultdict(lambda:defaultdict(Counter))
    for r in records:
        for name,a in r["arms"].items():
            v=a["outcomes"]
            tally=counts[r["kind"]][name]
            tally.update(cases=1,changed=int(a["key"]!=r["arms"]["usual"]["key"]))
            tally.update({k:int(b) for k,b in v.items() if k!="first_secure_control"})
    return counts


def worth(v):
    return (v["gf"]-1.5*v["ga"]+.12*v["attacking_third_ticks"]/HORIZON+.06*v["own_ticks"]/HORIZON
            -.35*v["yellow"]-1.5*v["red"])


def promising(a,b):
    return (a["changed"]>=3 and a["gf"]>=b["gf"] and a["ga"]<=b["ga"] and a["yellow"]<=b["yellow"]
            and a["red"]<=b["red"] and worth(a)>worth(b))


def main():
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),reference=identity(PARENT/"players/current"),
        groups={name:[str(p) for p in paths] for name,paths in groups.items()},
        method="Detect the first actual controlled touch near midfield after kickoff or a centre reset following "
        "a goal while we still have a clean sheet. Change one native button. Compare a short pass or forward "
        "first touch when we own it; compare meeting the projected touch or a slide within three metres when "
        "they own it. After a change all 149 following inputs are chosen by the normal responsive hosted "
        "incumbent. Reproduce every alternate state and card in native GRF. Measure goals, territory, secure "
        "control, passes and cards. Select one alternative per restart type on 80 training games. Require the "
        "frozen option to beat the incumbent on 20 tuning games with no worse goals or discipline before "
        "showing the choices and training frequencies to Inkling on separate fixtures."))
    plan=None
    for group in ("train","tune"):
        paths=groups[group]
        cache=cached_player(paths[0].parent)
        try:
            records=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for d in cache.specialists.values():
                d.db.close()
        result=summary(records)
        save(OUT/(group+"-result.json"),dict(matches=len(paths),types=result))
        if group=="train":
            plan={}
            for kind,arms in result.items():
                eligible=[key for key in arms if promising(arms[key],arms["usual"])]
                if eligible:
                    plan[kind]=max(eligible,key=lambda k:worth(arms[k]))
            frozen_json(OUT/"training-selection.json",dict(options=plan,training_games=len(paths)))
        elif group=="tune":
            passing={kind:key for kind,key in plan.items() if kind in result and promising(result[kind][key],result[kind]["usual"])}
            save(OUT/"selection.json",dict(qualified=passing,suggested_on_training=plan))
        print(group,len(paths),"matches", {k:{a:(z["gf"],z["ga"],z["regained_by_5s"]) for a,z in v.items()}
                                          for k,v in result.items()},flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
