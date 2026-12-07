"""Show a verified held-out turnover where the choice affected a goal against."""
import sys
from audit_pre_receipt_motion import groups
from finish_ground_outlet_matches import state_hash
from learn_hard_defensive_examples import OUT
from match_store import load_match,save
from play_crowded_warning import read
from render_receiver_place_decision import render_pair


def main(saved=False):
    choices=[]
    for path in groups()["second"]:
        cases=read(OUT/"second"/path.name.replace("match-","seed-"))["records"]
        actual=read(OUT/"secured/second"/path.name)
        for r,z in zip(cases,actual,strict=True):
            assert r["tick"]==z["tick"]
            if r["chosen"]==r["tag"]["original"]:continue
            a,b=[z["arms"][k] for k in ("current","alternative")]
            if bool(a["goals"])!=bool(b["goals"]):
                if saved and not a["goals"]:continue
                when=(a["goals"] or b["goals"])[0]
                if when<195:choices.append((when,r["seed"],path,r,z))
    if choices:
        stop,_,path,r,z=min(choices,key=lambda q:q[:2])
        duration=min(199,stop+4)
        if saved and z["arms"]["alternative"]["secured"] is not None:
            duration=min(199,max(duration,z["arms"]["alternative"]["secured"]+4))
        title="One turnover, two defensive decisions"
        reason=("Earliest goal avoided by the example direction on the held-out replays." if saved else
                "Earliest goal with different defensive outcomes on the held-out replay set.")
    else:
        for path in groups()["second"]:
            rs=read(OUT/"second"/path.name.replace("match-","seed-"))["records"]
            physical=read(OUT/"secured/second"/path.name)
            for r,z in zip(rs,physical,strict=True):
                if r["chosen"]!=r["tag"]["original"] and bool(z["arms"]["current"]["secured"])!=bool(z["arms"]["alternative"]["secured"]):
                    choices.append((r["seed"],r["tick"],path,r,z))
        if not choices:return
        _,_,path,r,z=min(choices,key=lambda q:q[:2]);duration=90
        title="Two ways to recover from the same turnover"
        reason="First held-out example with different settled recoveries."
    rows=load_match(path)["decisions"];tick=r["tick"]
    case=dict(seed=r["seed"],tick=tick,arms={})
    for arm,vals in r["arms"].items():
        case["arms"][arm]=dict(buttons=vals["buttons"],
            checks={str(j):state_hash(rows[tick+j]["state"]) for j in (range(duration+1) if arm=="current" else [0])})
    dest=OUT/("recovery-saved-goal.mp4" if saved else "defending-the-turnover.mp4")
    render_pair(path,case,("current","read"),("Current Inkling","Inkling with recovery examples"),dest,headline=title,
                mark_decision=True,post_ticks=duration,decision_label="TURNOVER")
    save(OUT/("saved-goal-video.json" if saved else "video.json"),dict(seed=r["seed"],tick=tick,decision_seconds=round(5*2/15,2),post_ticks=duration,
        reason=reason,measurements=z,clip=dest.name))


if __name__=="__main__":main("--saved" in sys.argv)
