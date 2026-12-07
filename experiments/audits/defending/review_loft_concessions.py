"""Trace each conceded goal to the last restart or change of team possession."""
from collections import Counter
import json
from audit_backward_flights import OUT,flights
from audit_hard_final_pass import describe,meters
from match_store import load_match,save


def origin(rows,t):
    before=rows[t-1]["state"]["score"]
    rebound=False
    for j in range(t-1,-1,-1):
        z=rows[j]["state"]
        if z["score"]!=before:
            return dict(kind="kickoff",tick=j+1,keeper_rebound=rebound)
        if z["mode"]!="normal":
            return dict(kind=z["mode"],tick=j,keeper_rebound=rebound)
        if z["possession"][0]!=0:continue
        n=z["possession"][1]
        # An AI goalkeeper briefly getting a glove to a shot at the goal line is part of the attack.
        if n==0 and z["active"]!=0 and z["ball"][0]<-.89:
            rebound=True
            continue
        return dict(kind="own_half_turnover" if z["ball"][0]<0 else "opposing_half_turnover",tick=j,
                    shirt=n,controlled=z["active"],ball_metres=meters(z["ball"]),action=rows[j].get("action"),
                    keeper_rebound=rebound)
    return dict(kind="kickoff",tick=0,keeper_rebound=rebound)


def collect(folder):
    records=[]
    for path in sorted(folder.glob("match-*.json")):
        g=load_match(path)
        rows=g["decisions"]+[dict(state=g["final_state"])]
        assert g["finished"] and len(rows)==3002
        airborne={}
        for e in flights(g):
            if e["outcome"]=="goal_against_before_next_possession":
                j=next(t for t in range(e["frame"]+1,len(rows)) if rows[t]["state"]["score"]!=rows[e["frame"]]["state"]["score"])
                airborne[j]=e
        goals=list(describe(g))
        assert len(goals)==g["score"][1]
        for goal in goals:
            t=goal["tick"]
            o=origin(rows,t)
            records.append(dict(seed=g["seed"],tick=t,minute=min(90,1+int(t*90/3000)),score=rows[t]["state"]["score"],
                                origin=o,seconds_from_origin=round((t-o["tick"])/10,1),backward_flight=airborne.get(t),spells=goal["spells"]))
    return records


def main():
    archive=OUT.parent/"return-first-touch/confirmation"
    report={}
    for key,folder in (("20_win_hard",OUT/"development/hard/ground_aim"),("archived_hard",archive/"hard/usual"),("archived_medium",archive/"medium/usual")):
        cases=collect(folder)
        others=[r for r in cases if not r["backward_flight"]]
        summary=dict(matches=len(list(folder.glob("match-*.json"))),conceded=len(cases),direct_flights=len(cases)-len(others),
                     others=Counter(r["origin"]["kind"] for r in others))
        report[key]=dict(summary=summary,cases=cases)
        print(key,summary,flush=True)
    save(OUT/"conceded-goals.json",report)


if __name__=="__main__":main()
