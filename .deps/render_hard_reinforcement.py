"""Show two actual hard games from their first same-state, same-menu model disagreement."""
from collect_hard_defense_rl import OUT,FRESH
from compare_dribble_pursuit import ROOT
from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from render_receiver_place_decision import render_pair


def inspect(seed):
    folders=[OUT/"fresh"/mode for mode in ("menu","trained")]
    games=[load_match(p/f"match-{seed}.json") for p in folders]
    rows=[g["decisions"] for g in games]
    t=next((i for i,(a,b) in enumerate(zip(*rows,strict=True)) if a["reply"]!=b["reply"]),None)
    if t is None or t<5 or t+81>=len(rows[0]):return
    a,b=[r[t] for r in rows]
    assert a["state"]==b["state"] and a["target_comparison"]==b["target_comparison"] and a["target_comparison"]["hard_defense_rl"]
    sc=a["state"]["score"];arms={};events={}
    for mode,rs in zip(("menu","trained"),rows,strict=True):
        period=rs[t:t+81]
        gf,ga=[x-y for x,y in zip(period[-1]["state"]["score"],sc)]
        secure=False;streak=0
        for row in period[1:41]:
            s=row["state"]
            if s["mode"]!="normal" or s["score"]!=sc:break
            streak=streak+1 if s["possession"][0]==0 else 0
            secure=secure or streak>=5
        events[mode]=dict(goals_for=gf,goals_against=ga,regained=secure,first=period[0]["action"])
        arms[mode]=dict(buttons="".join(r["reply"] for r in period),checks={str(j):state_hash(r["state"]) for j,r in enumerate(period)})
    return dict(seed=seed,tick=t,arms=arms,events=events)


if __name__=="__main__":
    cs=[c for seed in FRESH if (c:=inspect(seed))]
    if not cs:raise RuntimeError("No same-state differences to show")
    def rank(c):
        a,b=c["events"]["menu"],c["events"]["trained"]
        return (b["goals_against"]<a["goals_against"],b["regained"]>a["regained"],b["goals_for"]>a["goals_for"])
    selected=max(cs,key=rank)
    path=OUT/"fresh/menu"/f"match-{selected['seed']}.json"
    dest=OUT/"defensive-decision.mp4"
    render_pair(path,selected,("menu","trained"),("Original weights","After reinforcement learning"),dest,
                headline="Same hard opponent, same defensive decision",post_ticks=80)
    save(OUT/"replay-example.json",dict(seed=selected["seed"],tick=selected["tick"],events=selected["events"],
        selection="First model disagreement in each of twenty matches; prefer a prevented goal, then a secure regain. Illustrative."))
