"""Link native restart targets and offside whistles to the preceding touch on the current player."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from attribute_native_offside_touches import FUNCTION,TOUCH,replay_touches
from match_store import load_match,save
from onside_passing import margin
from test_hosted_restart_switch import BASE,OUT,PARENT


def trace(path):
    group=path.parent.parent.name;dest=OUT/"native-targets"/path.name
    if dest.is_file():
        return json.loads(dest.read_text())
    restarts=json.loads((PARENT/"free-kick-audit"/f"danger_read-{group}-danger_read"/path.name).read_text())
    g=load_match(path);rs=g["decisions"]
    lines=replay_touches(path,g,{r["kick"] for r in restarts},True)
    touches=[];kicks={};whistles={}
    for line in lines:
        code,*parts=line.split()
        if code=="P":
            tick,ms,side,n,act,initial,refined,released=map(int,parts[:8])
            kicks[ms,side,n]=dict(tick=tick,initial=initial,refined=refined,released=released)
        elif code=="T":
            t,ms,side,n,act,typ=map(int,parts)
            touches.append(dict(tick=t,ms=ms,team=side,shirt=n,act=FUNCTION[act],touch=TOUCH[typ]))
        elif code=="W":
            t,ms,side,offender,act,typ=map(int,parts)
            if side!=0:
                continue
            last,now=touches[-2:];assert now["shirt"]==offender and now["ms"]==ms and last["team"]==0
            kick=kicks.get((last["ms"],0,last["shirt"]))
            pos=rs[last["tick"]]["state"]
            w=dict(tick=t,offender=offender,source=last,targets=kick,
                beyond_line_m=round(margin(pos,offender),2),source_active=pos["active"])
            button={"short pass":"p","high pass":"h","long pass":"l","shot":"s"}.get(last["act"])
            if button:
                candidate=next((j for j in reversed(range(max(0,last["tick"]-14),last["tick"]+1))
                    if rs[j]["reply"]==button and rs[j]["state"]["active"]==last["shirt"] and rs[j]["state"]["mode"]=="normal"),None)
                if candidate is not None:
                    w.update(recent_button_tick=candidate,margin_at_recent_button=round(margin(rs[candidate]["state"],offender),2))
            whistles[t]=w
    result=[]
    for r in restarts:
        if r["team"]!=1 or r["action"]!="high pass":
            continue
        t=r["kick"];poss=next((j for j in range(t+1,min(t+66,len(rs))) if rs[j]["state"]["mode"]!="normal" or
            rs[j]["state"]["score"]!=rs[t]["state"]["score"] or rs[j]["state"]["possession"][0]>=0),None)
        first=rs[poss]["state"]["possession"] if poss is not None and rs[poss]["state"]["mode"]=="normal" and rs[poss]["state"]["score"]==rs[t]["state"]["score"] else None
        ps=[k for (ms,side,n),k in kicks.items() if side==1 and n==r["shirt"] and abs(k["tick"]-t)<=2]
        p=min(ps,key=lambda k:abs(k["tick"]-t)) if ps else None
        whistle=next((w for j,w in whistles.items() if r["start"]-3<=j<=r["start"]),None)
        result.append(dict(seed=g["seed"],release=t,targets=p,first=first,offside=whistle,conceded=r["conceded_at"]))
    save(dest,result);return result


if __name__=="__main__":
    (OUT/"native-targets").mkdir(exist_ok=True)
    ps=[p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        events=[r for batch in pool.map(trace,ps) for r in batch]
    def stats(rs):
        return dict(n=len(rs),target=Counter(str(r["targets"]["released"] if r["targets"] else None) for r in rs),
            opponent_control=Counter(str(r["first"][1]) for r in rs if r["first"] and r["first"][0]==1),
            offside_sources=Counter(w["source"]["act"] for r in rs if (w:=r["offside"])))
    report=dict(all=stats(events),goals=stats([r for r in events if r["conceded"]]))
    save(OUT/"native-targets.json",report);print(report,flush=True)
