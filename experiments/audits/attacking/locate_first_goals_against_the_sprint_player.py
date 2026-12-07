"""Compare the physical scoring kick with all opposition shots faced while a clean sheet was intact."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from time import sleep

from attribute_native_offside_touches import FUNCTION
from compare_clean_defenses import frozen_json
from hard_event_metrics import screened
from hard_evals import check,read,signature
from match_store import save
from shot_preparation import M,metres
from trace_first_control_in_our_box import in_box
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=TRACES.parent/"first-goal-threats"
DELIBERATE={4,5,6,7,8}


def shot_view(s,shirt):
    me=s["active"]
    point=metres(s["theirs"][shirt])
    keep=metres(s["ours"][0])
    players=[j for j,on in enumerate(s["ours_active"]) if j and on]
    gap,nearest=min((dist(metres(s["ours"][j]),point),j) for j in players)
    return dict(distance=dist(point,(-M,0)),width=abs(point[1]),depth=M+point[0],inside=in_box(s),
        carrier=s["possession"],active=me,active_gap=dist(metres(s["ours"][me]),point),
        active_screens=bool(me and screened(s,me,shirt)),nearest=nearest,nearest_gap=gap,
        any_screen=any(screened(s,j,shirt) for j in players),keeper_depth=M+keep[0],
        keeper_gap=dist(keep,point),sprint="sprint" in s["sticky"])


def inspect_match(d):
    states=d["states"]
    goal=next((i for i,s in enumerate(states) if s["score"][1]),None)
    stop=goal if goal is not None else len(states)-1
    kicks=[e for e in d["touches"] if e["tick"]<stop and e["kind"]==0 and e["action"] in DELIBERATE]
    # A stoppage clears the association with previous kicks. The scoring transition itself can start a kickoff.
    last_restart=next((i for i in range(stop-1,-1,-1) if states[i]["mode"]!="normal"),-1)
    last=next((e for e in reversed(kicks) if goal is not None and e["tick"]>=max(last_restart,stop-50)),None)
    shots=[]
    for k in kicks:
        if k["team"]==0 or k["action"]!=8:
            continue
        t=k["tick"]
        advances=[]
        for offset in (0,2,4,6,8,10):
            i=t-offset
            if i<0 or states[i]["score"]!=states[t]["score"] or states[i]["mode"]!="normal":
                continue
            advances.append(dict(tick=i,offset=offset,key=d["tape"][i],**shot_view(states[i],k["shirt"])))
        shots.append(dict(tick=t,ms=k["ms"],shirt=k["shirt"],scoring=k==last,reads=advances))
    event=None
    if goal is not None:
        touch=next((i for i in range(stop-1,last_restart,-1) if states[i]["possession"][0]==0),None)
        last_control=None if touch is None else dict(tick=touch,shirt=states[touch]["possession"][1],
            ball=metres(states[touch]["ball"]),key=d["tape"][touch],age=(stop-touch)/10)
        start=(touch if touch is not None else last_restart)+1
        prev=None
        entry=None
        for i in range(start,stop):
            side,shirt=states[i]["possession"]
            if side!=1:
                continue
            if in_box(states[i]):
                entry=dict(kind="first control inside" if prev is None else "carry" if shirt==prev else "new receiver",
                           tick=i,shirt=shirt)
                break
            prev=shirt
        last_contact=next((e for e in reversed(d["touches"]) if last_restart<=e["tick"]<stop),None)
        event=dict(tick=goal,leading_by=states[goal-1]["score"][0],last_kick=last,last_contact=last_contact,
                   last_control=last_control,entry=entry,last_restart=None if last_restart<0 else
                   dict(tick=last_restart,mode=states[last_restart]["mode"]),attack_start=start)
    return dict(seed=d["seed"],score=d["score"],first_goal=event,shots=shots)


def summarize(games):
    by_kick=Counter()
    by_lead=Counter()
    by_loss=Counter()
    entries=Counter()
    rates={}
    for g in games:
        first=g["first_goal"]
        if first:
            k=first["last_kick"]
            by_kick[("our " if k["team"]==0 else "their ")+FUNCTION[k["action"]] if k else "unattributed"]+=1
            by_lead[str(first["leading_by"])]+=1
            entries[first["entry"]["kind"] if first["entry"] else "no controlled entry"]+=1
            control=first["last_control"]
            if control and control["age"]<=8 and control["ball"][0]<0:
                label="own-half control in preceding 8 s"
            elif control:
                label="earlier control or control in attacking half"
            else:
                label="opponent possession from restart"
            by_loss[label]+=1
        for shot in g["shots"]:
            views={s["offset"]:s for s in shot["reads"]}
            if not {0,4}.issubset(views):
                continue
            at=views[0]
            early=views[4]
            tags=["all","inside box" if at["inside"] else "outside box",
                "shooter on ball at -0.4s" if early["carrier"]==[1,shot["shirt"]] else "shooter off ball at -0.4s",
                "screen at -0.4s" if early["any_screen"] else "no screen at -0.4s",
                "@ within 4 m at -0.4s" if early["active_gap"]<=4 else "@ beyond 4 m at -0.4s"]
            for tag in tags:
                c=rates.setdefault(tag,Counter())
                c.update(shots=1,first_concessions=int(shot["scoring"]))
    return dict(matches=len(games),first_concessions=sum(by_kick.values()),last_kick=by_kick,lead=by_lead,
                last_own_control=by_loss,box_entry=entries,shot_exposure=rates)


def inspect(job):
    group,path=job
    source=trace_path(group,path)
    dest=OUT/group/path.name
    checksum=signature(source)
    if dest.is_file():
        result=read(dest)
        check(result["source"]==checksum,"Source trajectory changed")
        return result
    result=dict(source=checksum,**inspect_match(load(source)))
    save(dest,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    design=read(TRACES/"design.json")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(TRACES/"design.json"),
        method="Identify the last deliberate kick within five seconds of each first concession and after the last "
               "stoppage. Record the last own control, first controlled box entry, score before conceding and all "
               "opponent shots before the first concession, including saves and misses. Compare each shooter's "
               "location and defensive cover up to one second before kick contact. The contact and score changes "
               "are observed. Timing and positions alone do not establish the cause."))
    report={}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            paths=[Path(x) for x in design["fixtures"][group]]
            (OUT/group).mkdir(exist_ok=True)
            waiting=list(paths)
            games=[]
            while waiting:
                ready=[p for p in waiting if trace_path(group,p).exists()]
                if not ready:
                    sleep(5)
                    continue
                games.extend(pool.map(inspect,[(group,p) for p in ready]))
                waiting=[p for p in waiting if p not in ready]
            card=summarize(games)
            check(card["first_concessions"]==sum(g["score"][1]>0 for g in games),"First-goal count does not reconcile")
            report[group]=card
            save(OUT/"results.json",report)
            print(group,card,flush=True)


if __name__=="__main__":
    main()
