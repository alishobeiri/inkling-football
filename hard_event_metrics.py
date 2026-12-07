"""Score the timing of defensive recovery, shot release, passing and reception in native replay forks."""
from math import dist
from statistics import median

from shot_preparation import metres

PASS = {"short pass","long pass","high pass"}
DEFENSE = {"covering a runner","standing or sliding challenge","second defensive read"}


def open_steps(initial, future):
    for step,s in enumerate(future,1):
        if s["score"]!=initial["score"] or s["mode"]!="normal":
            break
        yield step,s


def screened(s, defender, carrier):
    me=metres(s["ours"][defender])
    x,y=metres(s["theirs"][carrier])
    line=dist((x,y),(-54.4,0))
    if line<.1:
        return False
    a,b=(-54.4-x)/line,-y/line
    along=(me[0]-x)*a+(me[1]-y)*b
    cross=abs((me[0]-x)*b-(me[1]-y)*a)
    return 0<along<line and cross<=2 and dist(me,(x,y))<=6


def measure(initial,future,touches,task):
    active=initial["active"]
    phase=list(open_steps(initial,future))
    end=len(phase)
    # Include contacts in the native transition that scores or ends the opening phase.
    contacts=[e for e in touches if e["step"]<=min(len(future),end+1)]
    first_shot={team:next((e["step"] for e in contacts if e["team"]==team and e["action"]=="shot" and
                            e["type"]=="kicked"),None) for team in (0,1)}
    result=dict(goals_for=future[-1]["score"][0]-initial["score"][0],
                goals_against=future[-1]["score"][1]-initial["score"][1],
                shot_for=first_shot[0],shot_against=first_shot[1],open_steps=end)
    if task in DEFENSE:
        carrier=initial["possession"][1]
        gap=lambda s:dist(metres(s["ours"][active]),metres(s["theirs"][carrier]))
        behind=initial["ours"][active][0]>initial["theirs"][carrier][0]
        goal_side=None;block=None;hit=None
        for step,s in [(0,initial),*phase]:
            if (first_shot[1] is not None and step>=first_shot[1]) or s["possession"][0]==0:
                break
            if s["possession"][0]==1 and s["possession"][1]!=carrier:
                break
            if s["ours"][active][0]<=s["theirs"][carrier][0] and goal_side is None:
                goal_side=step
            if screened(s,active,carrier) and block is None:block=step
            if gap(s)<=2 and hit is None:hit=step
        streak=0;regain=None;winner=None
        for step,s in phase:
            streak=streak+1 if s["possession"][0]==0 else 0
            if streak==3:
                regain=step
                winner=phase[step-3][1]["possession"][1]
                break
        shot=first_shot[1]
        result.update(initially_behind=behind,initially_screening=screened(initial,active,carrier),
                      initially_close=gap(initial)<=2,goal_side=goal_side,shot_lane_block=block,within_2m=hit,
                      stable_regain=regain,regain_shirt=winner,
                      shot_before_regain=shot if shot is not None and (regain is None or shot<=regain) else None)
        return result
    first_loss=next(((step,s) for step,s in phase if s["possession"][0]==1),None)
    release=next((e for e in contacts if e["team"]==0 and e["shirt"]==active and e["type"]=="kicked"
                  and e["action"] in PASS and e["step"]<=20 and (not first_loss or e["step"]<=first_loss[0])),None)
    receipt=None;secured=None;moved=None;quick_release=None
    if release:
        for step,s in phase:
            if step<release["step"]:continue
            team,n=s["possession"]
            if team==1:break
            if team==0 and n!=active:
                receipt=(step,n,s)
                break
    if receipt:
        step,n,s=receipt
        if step+2<=end and all(z["possession"]==[0,n] for z in future[step-1:step+2]):
            secured=step+2
        until=min(end,step+5)
        early_end=next((j for j,z in phase[step:until] if z["possession"][0]>=0 and z["possession"]!=[0,n]),None)
        last=min(until,early_end) if early_end is not None else until
        quick_release=any(step<=e["step"]<=min(step+5,last+int(early_end is None and end<len(future))) and e["team"]==0 and e["shirt"]==n and
                          e["type"]=="kicked" and e["action"] in PASS|{"shot","header"} for e in contacts)
        if step+5<=len(future) or early_end is not None or end<len(future):
            moved=max((dist(metres(s["ours"][n]),metres(z["ours"][n]))
                       for _,z in phase[step-1:last] if z["possession"]==[0,n]),default=0.)
    target=release.get("target") if release else None
    result.update(pass_released=release["step"] if release else None,pass_type=release["action"] if release else None,
                  target=target if target is not None and target>=0 else None,
                  receiver=receipt[1] if receipt else None,receipt=receipt[0] if receipt else None,
                  secured_receipt=secured,receiver_05s_metres=moved,receiver_quick_release=quick_release,
                  own_offside=any(e["action"]=="offside whistle" and e["team"]==0 for e in contacts),
                  first_loss=first_loss[0] if first_loss else None,
                  loss_in_own_half=bool(first_loss and first_loss[1]["ball"][0]<0),
                  progressive_receipt=bool(receipt and metres(receipt[2]["ball"])[0]-metres(initial["ball"])[0]>=5))
    return result


def measurements(metric):
    yes=lambda x:x is not None
    within=lambda x,t:yes(x) and x<=t
    if "stable_regain" in metric:
        m=metric
        return {
            "regained_goal_side_2s":(m["initially_behind"],within(m["goal_side"],20)),
            "established_shot_lane_block_2s":(not m["initially_screening"],within(m["shot_lane_block"],20)),
            "closed_to_2m_within_1s":(not m["initially_close"],within(m["within_2m"],10)),
            "stable_regain_2s":(True,within(m["stable_regain"],20)),
            "stable_regain_8s":(True,yes(m["stable_regain"])),
            "opponent_shot_before_regain":(True,yes(m["shot_before_regain"])),
            "opponent_shot_by_2s":(True,within(m["shot_before_regain"],20))}
    m=metric
    return {"pass_released_2s":(True,yes(m["pass_released"])),
            "teammate_received_after_release":(yes(m["pass_released"]),yes(m["receipt"])),
            "receiver_held_three_ticks":(yes(m["receipt"]),yes(m["secured_receipt"])),
            "progressive_receipt":(yes(m["pass_released"]),m["progressive_receipt"]),
            "matched_engine_pass_target":(yes(m["target"]) and yes(m["receipt"]),m["target"]==m["receiver"]),
            "receiver_moved_1m_or_released_05s":(yes(m["receiver_05s_metres"]) or bool(m["receiver_quick_release"]),
                     bool(m["receiver_quick_release"]) or (m["receiver_05s_metres"] or 0)>=1),
            "own_offside_whistle":(True,m["own_offside"]),
            "own_half_turnover":(True,m["loss_in_own_half"]),
            "own_shot_8s":(True,yes(m["shot_for"]))}


def compare(rows):
    if not rows:raise ValueError("Expected at least one measured position")
    result={}
    for label in measurements(rows[0][0]):
        counts={}
        for side,index in (("usual",0),("chosen",1)):
            samples=[measurements(row[index])[label] for row in rows]
            successes=sum(bool(success) for eligible,success in samples if eligible)
            n=sum(bool(eligible) for eligible,_ in samples)
            counts[side]=dict(success=successes,opportunities=n,rate=successes/n if n else None)
        result[label]=counts
    times={}
    for label in (("shot_before_regain","stable_regain","goal_side") if "stable_regain" in rows[0][0]
                  else ("pass_released","receipt","shot_for")):
        pairs=[(a[label],b[label]) for a,b in rows if label!="goal_side" or a["initially_behind"]]
        common=[(b-a)/10 for a,b in pairs if a is not None and b is not None]
        times[label]=dict(both_events=len(common),median_change_seconds=median(common) if common else None,
                          only_usual=sum(a is not None and b is None for a,b in pairs),
                          only_chosen=sum(a is None and b is not None for a,b in pairs))
    return dict(cases=len(rows),metrics=result,paired_timing=times)
