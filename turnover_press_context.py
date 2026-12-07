"""Describe the first opponent receipt after a turnover and track the native pressure buttons."""
from math import hypot
from demonstration_scout import messages as normal_messages
from tactical_context import xy


def turnover(rows,index,rule):
    s=rows[index]["state"]
    if (index==0 or not s["active"] or s["mode"]!="normal" or s["possession"][0]!=1 or s["possession"][1]==0
            or rows[index-1]["state"]["possession"][0]==1 or not -.35<s["ball"][0]<.87):
        return None
    for r in reversed(rows[max(0,index-24):index]):
        p=r["state"]
        if p["mode"]!="normal" or p["score"]!=s["score"] or p["possession"][0]==1:
            return None
        if p["possession"][0]==0:
            break
    else:
        return None
    bx,by=xy(s["ball"]);mx,my=xy(s["ours"][s["active"]])
    behind=sum(pos[0]<bx for i,(pos,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and i not in (0,s["active"]))
    gap=hypot(mx-bx,my-by)
    facts={"gap":gap,"behind_ball":behind}
    leaf=rule
    while "button" not in leaf:
        leaf=leaf["left" if facts[leaf["field"]]<=leaf["threshold"] else "right"]
    return leaf["button"]


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"];cfg=game["features"]["turnover_press"]
    team="team_pressure" in s["sticky"];personal="pressure" in s["sticky"]
    if team or personal:
        start=next((j for j in range(index-1,max(-1,index-100),-1) if rows[j].get("reply")=="b"),None)
        mode=turnover(rows,start,cfg["rule"]) if start is not None else None
        age=rows[index]["frame"]-rows[start]["frame"] if start is not None else 100+rows[index]["frame"]%6
        ended=(start is None or mode not in ("both_18","teammate_12") or age>=(18 if mode=="both_18" else 12)
               or any(r["state"]["mode"]!="normal" or r["state"]["possession"][0]==0 for r in rows[start+1:index+1]))
        if ended:
            if age>30 and age%6!=0:
                return None
            detail=("The teammate is still pressing. B=release teammate pressure now"
                    if team else "Personal pressure is still on. C=release personal pressure now")
            caption="We won the ball back" if s["possession"][0]==0 else "Play stopped" if s["mode"]!="normal" else "The short counterpress has ended"
            line=f"{caption}. {detail}"
        elif age==1 and mode=="both_18" and team and not personal and s["possession"][0]==1:
            line="Your teammate is pressing the new carrier, with cover behind. c=join the press with @"
        else:
            return None
    else:
        mode=turnover(rows,index,cfg["rule"])
        if mode not in ("both_18","teammate_12"):
            return None
        reason=("Nine other outfield teammates are behind the ball" if mode=="both_18"
                else "@ is more than a metre from the ball")
        line=f"We just lost possession. {reason}. b=send a teammate to press their new carrier"
    normal=normal_messages(game,index)[-1]["content"]
    first=normal.split("preference is ",1)[1].split(". Alternative",1)[0]
    text=f"{line} | {first} and continue ordinary play."
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
