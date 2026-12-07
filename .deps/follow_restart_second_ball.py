"""Follow our first touch on a defensive free kick to the next receiver or interruption."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from match_store import load_match, save
from trace_native_concessions import scan
from verify_restart_recipient import OUT, BASE, PARENT


def after_first(rows, touches, t):
    initial=rows[t]["state"]
    end=min(len(rows),t+142)
    stop=next((j for j in range(t,end) if rows[j]["state"]["score"]!=initial["score"] or
               rows[j]["state"]["mode"]!="normal"),end)
    first=next((j for j in range(t,min(t+81,stop)) if rows[j]["state"]["possession"][0]>=0),None)
    if first is None:
        return dict(first=None)
    side,n=rows[first]["state"]["possession"]
    result=dict(first=[side,n],delay=first-t)
    if side!=0:
        return result
    next_stop=min(stop,first+61)
    other=next((j for j in range(first+1,next_stop) if rows[j]["state"]["possession"][0]>=0 and
                rows[j]["state"]["possession"]!=[0,n]),None)
    if other is not None:
        until=other
        next_side,shirt=rows[until]["state"]["possession"]
        outcome="teammate" if next_side==0 else "opponent"
    else:
        until=next_stop
        shirt=None
        if until==stop and stop<end:
            later=rows[stop]["state"]
            outcome="goal" if later["score"]!=initial["score"] else later["mode"]
        else:
            outcome="same player" if rows[until-1]["state"]["possession"]==[0,n] else "unresolved"
    tap=[e for e in touches if first-2<=e["tick"]<until and e["team"]==0 and e["shirt"]==n]
    release=next((e for e in tap if e["type"]=="kicked" and e["action"] in
                 ("short pass","long pass","high pass","shot","header")),None)
    last=tap[-1] if tap else None
    at_two=first+20
    maintained=(at_two<stop and all(rows[j]["state"]["possession"][0]!=1 for j in range(first,at_two+1)))
    own_at_two=maintained and rows[at_two]["state"]["possession"][0]==0
    result.update(next_owner=outcome,next_shirt=shirt,seconds=(until-first)/10,
                  native_kick=release["action"] if release else None,requested_target=release.get("targets") if release else None,
                  original_touch=next((e["action"] for e in tap if e["tick"]<first),None),
                  last_contact=last["action"] if last else None, kept_2s=own_at_two,
                  live_unowned_at_2s=maintained and not own_at_two, concedes_next_6s=any(
                      r["state"]["score"][1]>initial["score"][1] for r in rows[first:min(first+61,len(rows))]),
                  ball_x_m=round(initial["ball"][0]*54.4,1), first_x_m=round(rows[first]["state"]["ball"][0]*54.4,1))
    return result


def one(job):
    group,path=job
    data=json.loads((OUT/group/path.name).read_text())
    if not data:
        return []
    game=load_match(path)
    rows=game["decisions"]+[dict(state=game["final_state"])]
    contact=scan((path,OUT/"full-contacts"))["touches"]
    return [dict(seed=game["seed"],release=e["tick"],**after_first(rows,contact,e["tick"])) for e in data]


if __name__=="__main__":
    (OUT/"full-contacts").mkdir(exist_ok=True)
    groups={"original-targets":[p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")],
            "independent-targets":list((PARENT/"development/usual").glob("match-*.json"))}
    summary={}
    for group,paths in groups.items():
        with ProcessPoolExecutor(max_workers=3) as pool:
            data=[e for rs in pool.map(one,[(group,p) for p in paths]) for e in rs]
        ours=[e for e in data if e["first"] and e["first"][0]==0]
        summary[group]=dict(kicks=len(data),ours_first=len(ours),next=Counter(e["next_owner"] for e in ours),
                            kept_2s=sum(e["kept_2s"] for e in ours),
                            live_unowned_at_2s=sum(e["live_unowned_at_2s"] for e in ours),
                            immediate_losses=Counter((e["native_kick"] or e["last_contact"] or "unknown")
                                for e in ours if e["next_owner"]=="opponent"),
                            our_kicks=Counter(e["native_kick"] or "no pass or shot" for e in ours))
        save(OUT/("second-ball-"+group+".json"),data)
        print(group,summary[group],flush=True)
    save(OUT/"second-ball.json",summary)
