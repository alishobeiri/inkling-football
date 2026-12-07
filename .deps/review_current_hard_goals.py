"""Trace every goal conceded by the selected context and distinguish scoring first from protecting a lead."""
from collections import Counter
from math import dist
import json

from match_store import load_match, save
from play_first_touch_context import CONFIRM, GROUPS, OUT as PRIOR
from review_loft_concessions import origin
from shot_preparation import metres
from test_contact_refresh import OUT


def cases(path):
    g=load_match(path)
    rs=g["decisions"]+[dict(state=g["final_state"])]
    records=[]
    for i in range(1,len(rs)):
        score=rs[i-1]["state"]["score"]
        if rs[i]["state"]["score"][1]==score[1]:continue
        src=origin(rs,i)
        record=dict(seed=g["seed"],goal=i,before=score,first=score[1]==0,
                    phase="level" if score[0]==score[1] else "ahead" if score[0]>score[1] else "behind",
                    origin=src["kind"],origin_tick=src["tick"])
        if src["kind"]=="own_half_turnover":
            last=src["tick"];s=rs[last]["state"];n=s["possession"][1];t=last
            while t and rs[t-1]["state"]["possession"]==[0,n] and rs[t-1]["state"]["mode"]=="normal":
                t-=1
            arr=rs[t]["state"];body=metres(arr["ours"][n])
            room=min(dist(body,metres(p)) for p,on in zip(arr["theirs"],arr["theirs_active"]) if on)
            record.update(shirt=n,touch_ticks=last-t+1,controlled_at_loss=s["active"]==n,
                          arrival_room=round(room,2),initially_controlled=arr["active"]==n,action=rs[last].get("action"))
        records.append(record)
    assert len(records)==g["score"][1]
    return g["score"],records


def main():
    decision=json.loads((OUT/"decision.json").read_text());arm=decision["selected"]
    paths=[p for stage in ("screen","repeat") for block in ("a","b")
           for p in sorted((OUT/(stage+"-"+block)/arm).glob("match-*.json"))]
    if arm=="current":
        paths.extend(PRIOR/g/"coached"/f"match-{s}.json" for g,ss in {**GROUPS,**CONFIRM}.items() for s in ss)
    assert len(paths)==len({p.name for p in paths}) and len(paths) in (80,160)
    records=[];scores=[]
    for p in paths:
        g,events=cases(p);scores.append(g);records.extend(events)
    first=[r for r in records if r["first"]];losses=[r for r in first if r["origin"]=="own_half_turnover"]
    report=dict(selected_in_refresh_study=arm,fixtures=len(paths),goals=sum(s[1] for s in scores),games_conceding=len(first),
                clean_wins=sum(a>b and not b for a,b in scores),scoreless_draws=scores.count([0,0]),
                all_origins=Counter(r["origin"] for r in records),first_origins=Counter(r["origin"] for r in first),
                first_phase=Counter(r["phase"] for r in first),
                own_half_first=dict(total=len(losses),within_half_second=sum(r["touch_ticks"]<=5 for r in losses),
                    inside_two_metres=sum(r["arrival_room"]<2 for r in losses),keeper=sum(r["shirt"]==0 for r in losses)),
                records=records)
    save(OUT/"current-concessions.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="records"}),flush=True)


if __name__=="__main__":main()
