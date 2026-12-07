"""Show the same hard-game position with a carry and with the earlier short pass."""
from pathlib import Path
from audit_pre_receipt_motion import groups
from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from play_crowded_warning import read
from probe_early_ground_outlet import OUT
from render_receiver_place_decision import render_pair

def main():
    cases=[]
    for p in groups()["second"]:
        rs=read(OUT/"second"/p.name.replace("match-","seed-"))
        physical=read(OUT/"physical/second"/p.name)
        for r,native in zip(rs["records"],physical,strict=True):
            a,b=[r["arms"][v] for v in ("current","read")]
            if b["gf"]<=a["gf"] or r["chosen"]!="p" or not native["arms"]["read"]["kick"]:continue
            cases.append((p,r,native))
    if not cases:return
    p,r,z=cases[0];g=load_match(p);t=r["tick"]
    case=dict(seed=g["seed"],tick=t,arms={})
    for name in ("current","read"):
        arm=r["arms"][name];checks={}
        if name=="current":checks={str(j):state_hash(g["decisions"][t+j]["state"]) for j in range(150)}
        checks["150"]=arm["end_hash"]
        case["arms"][name]=dict(buttons=arm["buttons"]+"5",checks=checks)
    render_pair(p,case,("current","read"),("Forward carry","Earlier ground pass"),OUT/"early-pass-replay.mp4",
                headline="Same hard opponent, same ball, two decisions",mark_decision=True,post_ticks=150)
    save(OUT/"video-example.json",dict(seed=g["seed"],tick=t,criterion="First second-cohort ground-pass choice followed by an extra goal within 15 seconds.",
                                       branches={k:{v:r["arms"][k][v] for v in ("gf","ga","outlet","own_half_loss")} for k in ("current","read")},native=z))
if __name__=="__main__":main()
