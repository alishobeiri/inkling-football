"""Count lead-protection exposure, opponent recoveries, and the origins of first concessions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys
from match_store import load_match,save
from play_first_touch_context import OUT,GROUPS,CONFIRM
from review_loft_concessions import origin


def measure(path):
    game=load_match(path);rows=[*game["decisions"],dict(state=game["final_state"])]
    c=Counter();previous=None
    for i,row in enumerate(rows):
        s=row["state"];score=s["score"]
        if i and rows[i-1]["state"]["score"][1]==0 and score[1]>0:
            had_lead=rows[i-1]["state"]["score"][0]>0
            c["first_concessions"]+=1
            c["first_while_ahead"]+=had_lead
            c["first_ahead_own_half_loss"]+=had_lead and origin(rows,i)["kind"]=="own_half_turnover"
        if not(score[0]>0 and score[1]==0 and s["mode"]=="normal"):
            previous=None
            continue
        c["clean_lead_ticks"]+=1
        if s["possession"][0]>=0:
            if s["possession"][0]==1 and previous is not None and previous[0]==0 and previous[1]<0:
                c["confirmed_own_half_losses"]+=1
            previous=(s["possession"][0],s["ball"][0])
        if s["ball"][0]<0 and s["possession"][0]==0:
            c["own_half_possession_ticks"]+=1
        if tag:=row.get("lead_contact"):
            c["menus"]+=1
            changed=row["reply"]!=tag["original"]
            c["changed"]+=changed
            if changed:
                c["changed_loose" if tag["phase"]==-1 else "changed_opponent"]+=1
                # The opportunity denominator includes contests we never win.
                active=s["active"];regained=stable=False;streak=0
                for nxt in rows[i+1:i+16]:
                    z=nxt["state"]
                    if z["score"]!=score or z["mode"]!="normal":break
                    regained|=z["possession"]==[0,active]
                    streak=streak+1 if z["possession"][0]==0 else 0
                    stable|=streak>=5
                c["active_gained_within_1_5s"]+=regained;c["team_secured_within_1_5s"]+=stable
    return dict(seed=game["seed"],score=game["score"],counts=c)


if __name__=="__main__":
    confirm="--confirm" in sys.argv
    label="confirmation" if confirm else "screen"
    summary=json.loads((OUT/(label+".json")).read_text())
    totals={};games={}
    for m in summary["overall"]:
        paths=[OUT/g/m/f"match-{s}.json" for g,ss in (CONFIRM if confirm else GROUPS).items() for s in ss]
        with ProcessPoolExecutor(2) as pool:rows=list(pool.map(measure,paths))
        games[m]=rows;totals[m]=sum((Counter(r["counts"]) for r in rows),Counter())
    save(OUT/(label+"-exposure.json"),dict(overall=totals,matches=games))
    print(json.dumps(totals),flush=True)
