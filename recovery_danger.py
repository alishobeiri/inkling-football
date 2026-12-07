"""Observable conditions at the instant of a contested regain in our own half."""
from passing_targets import held_key
from tactical_context import xy


def situations(s):
    x,y=xy(s["ball"])
    moving=s["ball_direction"][0]*544
    outfield=[xy(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j not in (0,s["active"]) and on]
    goal_side=sum(px<x and abs(py)*54.4<20.16 for px,py in outfield)
    return dict(all=True,defensive_third=x<-1/3,near_box=x<-.56,
                little_cover=goal_side<=2,retreating_ball=moving<-3,
                backward_aim=held_key(s) in ("4","7","1"),tight_centre=abs(y)*54.4<=10)


def eligible(rows, index, cfg):
    from recovery_sequence import start_of_recovery
    start=start_of_recovery(rows,index)
    if start is None:
        return False
    first=rows[start]["state"]
    if cfg.get("where") and not situations(first)[cfg["where"]]:
        return False
    if not cfg.get("phase"):
        return True
    if cfg["phase"] not in ("carrier_only","after_release"):
        raise ValueError("Unknown recovery phase")
    shirt=first["active"]
    released=any(r["state"]["active"]!=shirt or r["state"]["possession"]!=[0,shirt]
                 for r in rows[start:index+1])
    return released==(cfg["phase"]=="after_release")
