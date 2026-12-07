"""Count where the first concession and the first dangerous attack follow a restart in actual Hard matches."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

from compare_clean_defenses import frozen_json
from attribute_native_offside_touches import replay_touches
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import TRIALS,check,read,signature,verified_game
from match_store import save
from replay_box_entry_choices import fixtures
from shot_preparation import M,metres


OUT=TRIALS/"keeping-possession-after-the-restart-v1"/"native-releases"


def sequence(states,start,end,mode,touch):
    s=states[start]
    if touch is None:
        return dict(tick=start,mode=mode,ambiguous=True)
    team=touch["team"]
    direction=1 if team==0 else -1
    origin=direction*metres(s["ball"])[0]
    stable=0
    progress=False
    entered=False
    goal=False
    first_control=None
    first_shirt=None
    score=s["score"]
    endpoint="full time"
    last=end
    for t in range(end,len(states)):
        z=states[t]
        last=t
        if z["score"]!=score:
            goal=z["score"][team]>score[team]
            endpoint="scored" if goal else "conceded"
            break
        if z["mode"]!="normal":
            endpoint="stoppage"
            break
        side,shirt=z["possession"]
        if side==team:
            if first_control is None:
                first_control=team
                first_shirt=shirt
            x,y=metres(z["ball"])
            progress|=direction*x-origin>=12
            entered|=direction*x>=M-16.5 and abs(y)<=20.2
        elif side>=0 and first_control is None:
            first_control=side
            first_shirt=shirt
        stable=stable+1 if side==1-team else 0
        if stable>=3:
            endpoint="other team settled"
            break
    return dict(tick=start,live=end,release=touch["tick"],mode=mode,team=team,taker=touch["shirt"],contact=touch,origin_m=origin,
                score=score,first_live_side=first_control,first_live_shirt=first_shirt,advanced=progress,entered=entered,
                scored=goal,endpoint=endpoint,end_tick=last,elapsed=(last-end)/10)


def fixture(job):
    group,path=job
    dest=OUT/group/path.name
    stamp=signature(path)
    if dest.is_file():
        packet=read(dest)
        check(packet["source"]==stamp,"Different restart source")
        return packet
    g=verified_game(path.parent,int(path.stem[6:]))
    rows=g["decisions"]
    states=[r["state"] for r in rows]+[g["final_state"]]
    windows=[]
    for mode,interval in groupby(range(len(rows)),key=lambda t:states[t]["mode"]):
        ts=list(interval)
        if mode=="normal" or states[ts[0]]["score"][1]:
            continue
        windows.append((ts[0],ts[-1]+1,mode))
    for t,s in enumerate(states[:-1]):
        if s["mode"]!="normal" or s["score"][1] or s["ball"][:2]!=[0.,0.] or s["ball_direction"][:2]!=[0.,0.]:
            continue
        if (t==0 or states[t-1]["score"]!=s["score"] or
            abs(s["steps_left"]-1500)<10 and abs(states[t-1]["ball"][0])>.15):
            windows.append((t,t,"centre restart"))
    touches=physical_log(replay_touches(path,g,{t for t,_,_ in windows},True))
    events=[]
    for start,end,mode in sorted(windows):
        if mode=="centre restart":
            contact=next((c for c in touches if start<=c["tick"]<start+15 and
                          abs(states[c["tick"]]["ball"][0])<.10 and abs(states[c["tick"]]["ball"][1])<.1),None)
            if start and contact and states[start-1]["score"]!=states[start]["score"]:
                check(states[start-1]["score"][1-contact["team"]]<states[start]["score"][1-contact["team"]],
                      "Centre restart credited to the side that scored")
        else:
            candidates=[c for c in touches if start<=c["tick"]<end and c["kind"]==0]
            contact=next((c for c in candidates if c["action"] in (4,5,6,7,8,14)),None)
            if contact is None:
                contact=candidates[-1] if candidates else None
            observed={tuple(s["possession"]) for s in states[start:end] if s["possession"][0]>=0}
            if observed and contact:
                check((contact["team"],contact["shirt"]) in observed,"Restart contact differs from observed taker")
        events.append(sequence(states,start,end,mode,contact))
    packet=dict(seed=g["seed"],source=stamp,conceded=g["score"][1]>0,events=events)
    save(dest,packet)
    return packet


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),method="Enumerate all kicks, throws and "
        "corners while the clean sheet is intact, including centre restarts that appear in normal game mode. "
        "Identify the side and shirt from native ball contacts at release. End the attack at the next restart, "
        "either goal, or three consecutive ticks of possession by the "
        "opposing side. Record both sides, successful restarts, first live control, twelve-metre progress and box "
        "entry. Identify direct first concessions once per game. Do not attribute goals to the opening button."))
    for group in ("public","archived"):
        paths=fixtures()[group]
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            games=list(pool.map(fixture,[(group,p) for p in paths]))
        counts=defaultdict(Counter)
        ambiguous=0
        for g in games:
            credited=0
            for e in g["events"]:
                if e.get("ambiguous"):
                    ambiguous+=1
                    continue
                team=e["team"]
                label=("our " if team==0 else "their ")+e["mode"]
                counts[label].update(events=1,first_team=e["first_live_side"]==team,other_first=e["first_live_side"]==1-team,
                    advanced=e["advanced"],box=e["entered"],scored=e["scored"],conceded=e["endpoint"]=="conceded")
                credited+=int((e["scored"] and team==1) or (e["endpoint"]=="conceded" and team==0))
            check(credited<=int(g["conceded"]),"Double-counted the first concession")
        report=dict(matches=len(games),first_goals_against=sum(g["conceded"] for g in games),ambiguous=ambiguous,counts=counts)
        save(OUT/(group+"-report.json"),report)
        print(group,report,flush=True)


if __name__=="__main__":
    main()
