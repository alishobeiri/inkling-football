"""Render a matched first disagreement and describe what happens near the ball."""
import json
from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from play_first_touch_context import OUT,GROUPS
from render_receiver_place_decision import render_pair


def outcome(rows,start,post):
    first=rows[start]["state"];score=first["score"];owned=streak=0;stable=False;won=None
    for age,r in enumerate(rows[start+1:start+post+1],1):
        s=r["state"]
        if age<=40 and s["score"]==score and s["mode"]=="normal":
            side,n=s["possession"];owned+=side==0
            if won is None and side==0:won=age
            streak=streak+1 if side==0 else 0;stable|=streak>=5
        elif s["score"]!=score or s["mode"]!="normal":break
    end=rows[start+post]["state"]["score"]
    return dict(first_own_tick=won,own_ticks=owned,secure=stable,gf=end[0]-score[0],ga=end[1]-score[1])


def main():
    report=json.loads((OUT/"screen.json").read_text());arm=report["selected"] or "coached";cases=[]
    for g,seeds in GROUPS.items():
        for seed in seeds:
            baseline=OUT/g/"usual"/f"match-{seed}.json"
            games=[load_match(p) for p in (baseline,OUT/g/arm/baseline.name)]
            a,b=[v["decisions"] for v in games]
            t=next((i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x["reply"]!=y["reply"]),None)
            if t is None or t<6 or t+80>=len(a):continue
            assert a[t]["state"]==b[t]["state"] and b[t]["lead_contact"]["original"]==a[t]["reply"]
            info=[outcome(r,t,80) for r in (a,b)]
            x,y=info
            rank=(x["ga"]>y["ga"],y["secure"] and not x["secure"],min(10,y["own_ticks"]-x["own_ticks"]))
            cases.append((rank,seed,t,baseline,info,arm))
    if not cases:return
    rank,seed,t,baseline,info,arm=max(cases,key=lambda c:(c[0],-c[1]))
    g=baseline.parent.parent.name
    case=dict(seed=seed,tick=t,arms={})
    for name in ("usual",arm):
        rows=load_match(OUT/g/name/baseline.name)["decisions"][t:t+81]
        case["arms"][name]=dict(buttons="".join(r["reply"] for r in rows),checks={str(j):state_hash(r["state"]) for j,r in enumerate(rows)})
    render_pair(baseline,case,("usual",arm),("Original context","Contact and exit context"),
                OUT/"first-touch-comparison.mp4",headline="Two decisions at the same contested ball",mark_decision=True,post_ticks=80)
    save(OUT/"replay-example.json",dict(seed=seed,tick=t,variant=arm,original=info[0],candidate=info[1],
        selection="First different button per paired match. Prefer an avoided eight-second concession, a secure recovery, "
        "then extra possession within four seconds. This illustrative selection is separate from the match comparison."))


if __name__=="__main__":main()
