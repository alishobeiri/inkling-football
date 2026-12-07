"""Trace the last native touches and defensive position before every conceded goal."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import sys

from attribute_native_offside_touches import FUNCTION,TOUCH,replay_touches
from match_store import load_match,save
from probe_contested_sprint import OUT
from review_loft_concessions import origin
from shot_preparation import metres


def analyze(path):
    g=load_match(path)
    if g["score"][1]==0:return []
    rows=g["decisions"]+[dict(state=g["final_state"])]
    goals=[i for i in range(1,len(rows)) if rows[i]["state"]["score"][1]>rows[i-1]["state"]["score"][1]]
    assert len(goals)==g["score"][1]
    lines=replay_touches(path,g,set(goals)|{t-1 for t in goals},True)
    touches=[]
    for line in lines:
        if not line.startswith("T "):continue
        _,tick,_,team,shirt,function,touch=line.split()
        if int(tick)>=0:touches.append(dict(t=int(tick),team=int(team),player=int(shirt),action=FUNCTION[int(function)],touch=TOUCH[int(touch)]))
    records=[]
    for i in goals:
        first=origin(rows,i); start=first["tick"]
        # Include the touch that sent the ball loose at a turnover or rare deflection.
        recent=[x for x in touches if max(0,start-15)<=x["t"]<i]
        last_ours=next((x for x in reversed(recent) if x["team"]==0),None)
        opp_shot=next((x for x in reversed(recent) if x["team"]==1 and x["action"] in ("shot","header") and x["touch"]=="kicked"),None)
        cover=None
        if opp_shot:
            s=rows[opp_shot["t"]]["state"];n=opp_shot["player"];shooter=metres(s["theirs"][n])
            outfield=[(dist(metres(p),shooter),j) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j!=0]
            near,mark=min(outfield);j=s["active"]
            cover=dict(shooter_distance_to_goal=round(dist(shooter,(-54.4,0)),1),marker=mark,marker_gap=round(near,1),
                       active=j,active_gap=round(dist(shooter,metres(s["ours"][j])),1),button=rows[opp_shot["t"]]["reply"])
        records.append(dict(seed=g["seed"],tick=i,origin=first,last_ours=last_ours,opponent_shot=opp_shot,
            cover=cover,sprint_choices_last_10s=[dict(t=j,button=rows[j]["reply"]) for j in range(max(0,i-100),i) if "sprint_touch" in rows[j]],
            last_native_touch=recent[-1] if recent else None))
    return records


if __name__=="__main__":
    stage=sys.argv[1];folder=OUT/"full-matches"/stage
    for mode in ("control","usual"):
        ps=sorted((folder/mode).glob("match-*.json"));assert len(ps)==20
        with ProcessPoolExecutor(max_workers=2) as pool:records=[r for rs in pool.map(analyze,ps) for r in rs]
        counts=Counter(r["origin"]["kind"] for r in records)
        save(folder/(mode+"-conceded.json"),dict(matches=len(ps),origins=counts,goals=records))
        print(stage,mode,counts)
