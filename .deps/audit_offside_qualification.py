"""Check how many qualification concessions came directly after our verified offside free kicks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from audit_referee_offsides import inspect
from label_offside_attempts import OUT
from match_store import save,load_match
from compare_dribble_pursuit import ROOT

FOLDER=OUT/"complete-review"
def one(p):
    game=load_match(p);rows=game["decisions"]+[dict(state=game["final_state"])]
    calls=inspect(p)["offsides"];offsides=[e["decision"] for e in calls if e["awarded_to"]==1];goals=[]
    for i,row in enumerate(rows[:-1]):
        s=row["state"];z=rows[i+1]["state"]
        if z["score"][1]<=s["score"][1]:continue
        preceding=[t for t in offsides if t<i]
        t=preceding[-1] if preceding else None
        direct=False;touches=None;gap=None
        if t is not None:
            gap=i-t
            clip=[r["state"] for r in rows[t+1:i+1]]
            open_play=False;interrupted=False;touches=0
            for k in clip:
                if not open_play:
                    if k["mode"]=="free_kick":continue
                    open_play=True
                if k["mode"]!="normal":interrupted=True
                touches+=k["possession"][0]==0
            direct=gap<=120 and open_play and not interrupted and touches==0
        goals.append(dict(seed=game["seed"],tick=i,score=z["score"],most_recent_offside=t,ticks_since=gap,our_controlled_ticks=touches,direct_from_offside=direct))
    return len(offsides),goals
if __name__=="__main__":
    p=ROOT/json.loads((FOLDER/"official-medium.json").read_text())["folder"]
    with ProcessPoolExecutor(max_workers=3) as pool:out=list(pool.map(one,p.glob("match-*.json")))
    z=[g for n,gs in out for g in gs]
    assert len(z)==json.loads((p/"result.json").read_text())["goals_against"]
    report=dict(fixtures=len(out),our_offsides=sum(n for n,gs in out),conceded=len(z),direct=sum(g["direct_from_offside"] for g in z),goals=z,
                method="A native-confirmed attacking offside followed by an opponent goal within 120 simulation ticks with no intervening restart or controlled touch by our team.")
    save(FOLDER/"official-offside-goals.json",report)
    print({k:report[k] for k in ("fixtures","our_offsides","conceded","direct")})
