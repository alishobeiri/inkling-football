"""Distinguish the likely receiver of a proposed turn from other players in that direction."""
from moving_offside import projection
from onside_passing import POWER,margin
from passing_targets import held_key,receiver_on_heading,receivers

def turn_targets(rows,i,requested):
    s=rows[i]["state"]
    start=next(j for j in range(i-1,max(-1,i-17),-1) if rows[j].get("reply") in POWER)
    key=rows[start]["reply"];pitch=receivers(s,rows[i-1]["state"])
    target=receiver_on_heading(*pitch,requested,POWER[key])[0]
    short_target=receiver_on_heading(*pitch,requested,POWER["p"])[0]
    return start,key,pitch,target,short_target

def agreed_risky_receiver(rows,i,requested):
    s=rows[i]["state"]
    _,_,_,target,short_target=turn_targets(rows,i,requested)
    if short_target==target and max(margin(s,target),projection(s,target,3))>0:
        return target

def conditions(rows,i,requested):
    s=rows[i]["state"]
    start,key,pitch,target,short_target=turn_targets(rows,i,requested)
    now=margin(s,target);later=projection(s,target,3)
    original=receiver_on_heading(*pitch,held_key(s),POWER[key])[0]
    return {"likely_receiver":max(now,later)>0,
            "likely_receiver_now":now>0,
            "both_distances":max(now,later)>0 and short_target==target,
            "clearly_over":min(now,later)>.5,
            "first_steer":i-start<=1,
            "first_two":i-start<=2,
            "turn_upfield":requested in "369" and held_key(s) not in "369",
            "support_behind_ball":s["ours"][original][0]<s["ball"][0],
            "short_ground":key=="p","through_ball":key=="l"}
