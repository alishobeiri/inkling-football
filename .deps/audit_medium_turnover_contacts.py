"""Identify the last physical touch on our goals against after losing the ball in our half."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from compare_box_receiver_handoffs import OUT
from match_store import load_match, save
from review_loft_concessions import origin
from trace_native_concessions import scan


def extract(path, contact_folder=None):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    if g["score"][1]==0:
        return []
    game=scan((path,contact_folder if contact_folder is not None else OUT/"turnover-contacts"))
    records=[]
    for t in game["conceded"]:
        o=origin(rows,t)
        if o["kind"]!="own_half_turnover":
            continue
        j=o["tick"];n=o["shirt"]
        # The first subsequent controlled opposing possession bounds the pass in flight.
        end=next((i for i in range(j+1,t+1) if rows[i]["state"]["possession"][0]==1),t)
        begin=j
        while begin>0:
            s=rows[begin-1]["state"]
            if s["possession"] not in ([0,n],[-1,-1]) or s["mode"]!="normal" or s["score"]!=rows[j]["state"]["score"]:
                break
            begin-=1
        # State t describes play after native step t-1; that step can be the receiving touch.
        events=[e for e in game["touches"] if max(0,begin-1)<=e["tick"]<end and e["team"]==0 and e["shirt"]==n]
        last=events[-1] if events else None
        outcome="uncertain"
        if last:
            if last["type"]=="kicked" and last["action"] in ("short pass","long pass","high pass"):
                outcome="released "+last["action"]
            else:
                outcome="last touch "+last["action"]+" ("+last["type"]+")"
        records.append(dict(seed=g["seed"],goal=t,last_own_possession=j,first_opposing_control=end,
            last_owner=n,spell_start=begin,seconds_to_goal=round((t-j)/10,1),outcome=outcome,
            last_touch=last,buttons="".join(r["reply"] for r in rows[max(begin,j-12):min(end,j+5)]),
            lost_at=o["ball_metres"]))
    return records


if __name__=="__main__":
    dest=OUT/"turnover-contacts"
    dest.mkdir(exist_ok=True)
    ps=sorted((OUT/"development/usual").glob("match-*.json"))
    assert len(ps)==20
    with ProcessPoolExecutor(max_workers=2) as pool:
        results=[r for group in pool.map(extract,ps) for r in group]
    counts=Counter(r["outcome"] for r in results)
    save(OUT/"own-half-turnover-goals.json",dict(counts=counts,events=results))
    print(len(results),counts,flush=True)
