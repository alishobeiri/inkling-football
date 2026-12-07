"""Count completed open-play passes in each possession that led to a goal or turnover."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from grade_movement_after_receiving_a_pass import OUT as RECEIPTS
from hard_evals import check,read,signature
from match_store import save
from shot_preparation import M,metres
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=RECEIPTS/"passing-moves"


def moves(states,events,stop):
    # A reception can enter a move only if its own original kick also occurred in that move.
    arrivals=defaultdict(list)
    for e in events:
        if e["controlled_receipt"]:
            arrivals[e["receipt"]["tick"]].append(e)
    spells=[]
    unlinked=0
    current=None
    for t,s in enumerate(states[:stop+1]):
        goal=t>0 and s["score"][0]>states[t-1]["score"][0]
        their_goal=t>0 and s["score"][1]>states[t-1]["score"][1]
        side,shirt=s["possession"]
        if goal or their_goal or s["mode"]!="normal" or side==1:
            if current is None:
                unlinked+=int(goal)
            else:
                current.update(end=t,goal=bool(goal),ending="goal" if goal else "conceded" if their_goal
                               else "stoppage" if s["mode"]!="normal" else "opponent control")
                spells.append(current)
                current=None
            continue
        if current is None:
            if side!=0:
                continue
            current=dict(start=t,field_x=metres(s["ball"])[0],passes=0,return_pass=False,central_cross=False,
                         last_pass=None)
        for e in arrivals[t]:
            if e["tick"]<current["start"]:
                continue
            end=metres(s["ball"])
            origin=metres(states[e["tick"]]["ball"])
            prev=current["last_pass"]
            receiver=e["receipt"]["shirt"]
            current["return_pass"]|=bool(prev and prev["passer"]==receiver and prev["receiver"]==e["passer"]
                                         and t-prev["tick"]<=32)
            current["central_cross"]|=(e["type"]=="high pass" and origin[0]>0 and abs(origin[1])>=20.16
                                       and end[0]>=M-16.5 and abs(end[1])<=12)
            current["passes"]+=1
            current["last_pass"]=dict(tick=t,passer=e["passer"],receiver=receiver)
    return spells,unlinked,current is not None


def inspect(job):
    group,path=job
    dest=OUT/group/path.name
    trace=trace_path(group,path)
    receipts=RECEIPTS/group/path.name
    hashes=[signature(trace),signature(receipts)]
    if dest.is_file():
        r=read(dest)
        check(r["source"]==hashes,"Different passing-move data")
        return r
    d=load(trace)
    r=read(receipts)
    check(r["source"]==hashes[0],"Pass receptions came from a different match")
    stop=len(d["states"])-56
    spells,unlinked,censored=moves(d["states"],r["events"],stop)
    goals=d["states"][stop]["score"][0]
    check(goals==unlinked+sum(e["goal"] for e in spells),"Goal attribution failed to reconcile")
    out=dict(source=hashes,seed=d["seed"],goals=goals,unlinked=unlinked,censored=censored,
             excluded_late_goals=d["score"][0]-goals,moves=spells)
    save(dest,out)
    return out


def summarize(games):
    buckets=defaultdict(Counter)
    for g in games:
        for m in g["moves"]:
            categories=["3+" if m["passes"]>=3 else str(m["passes"])]
            if m["return_pass"]:
                categories.append("return combination")
            if m["central_cross"]:
                categories.append("wide loft to central box")
            for label in categories:
                buckets[label].update(moves=1,goals=int(m["goal"]),ended_with_their_control=int(m["ending"]=="opponent control"))
                zone="own half" if m["field_x"]<0 else "attacking half"
                buckets[zone+" / "+label].update(moves=1,goals=int(m["goal"]))
    return dict(matches=len(games),counts=dict(buckets),goals=sum(g["goals"] for g in games),
                goals_without_open_play_move=sum(g["unlinked"] for g in games),
                excluded_late_goals=sum(g["excluded_late_goals"] for g in games),censored=sum(g["censored"] for g in games))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),receipts=signature(RECEIPTS/"design.json"),
        method="An open-play move begins at own control and ends at first opponent control, a score or a stoppage. "
        "Count completed physical passes by @ to a different teammate in the same move. Give each move and goal "
        "one pass-count category. Return combinations and wide lofts into the central box are overlapping tags. "
        "Use the common observed interval ending 5.5 seconds before full time, because late passes were censored "
        "in the receipt log. Report unlinked goals and incomplete spells separately. Split by starting half."))
    results={}
    for group,paths in read(TRACES/"design.json")["fixtures"].items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            games=list(pool.map(inspect,[(group,Path(p)) for p in paths]))
        results[group]=summarize(games)
        print(group,results[group],flush=True)
    save(OUT/"results.json",results)


if __name__=="__main__":
    main()
