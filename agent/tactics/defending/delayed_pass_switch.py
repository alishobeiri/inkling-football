"""Read the actual automatic handoff before asking the game for another defender."""
from math import dist
from pass_defender_assignment import read,SWITCH_SYSTEM
from tactical_context import xy
SYSTEM=SWITCH_SYSTEM
def decision(rows,i,mode,forecast):
    wait={"wait_one":1,"wait_two":2,"retry_switch":2}[mode]
    s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"][0]!=-1:return None
    if mode=="retry_switch":
        initial=read(rows,i,forecast)
        if initial and initial["switch"] and not any(r.get("reply")=="w" for r in rows[max(0,i-6):i]):
            return (f"The pass is travelling toward their #{initial['receiver']}. A teammate is closer to the inside shoulder. "
                    "w=ask to switch to a defender near the receiver | 5=stay with the current defender",("w","5"))
    j=i-wait
    if j<1 or any(r["state"]["mode"]!="normal" or r["state"]["possession"][0]!=-1 or r["state"]["score"]!=s["score"] for r in rows[j:i]):
        return None
    if any(r.get("reply")=="w" for r in rows[max(0,j-6):j]):return None
    if mode=="retry_switch":
        if rows[j].get("reply")!="w" or any(r.get("reply")=="w" for r in rows[j+1:i]):return None
    elif any(r.get("reply")=="w" for r in rows[j:i]):return None
    info=read(rows,j,forecast)
    if not info or not info["switch"] or info["shirt"]==n:return None
    target=info["target"];want=info["shirt"]
    if not s["ours_active"][want]:return None
    def gap(shirt):
        q=xy(s["ours"][shirt]);v=xy(s["ours_direction"][shirt]);t=min(4,info["eta"]-wait)
        return dist((q[0]+t*v[0],q[1]+t*v[1]),target)*54.4
    if gap(n)<gap(want)+2.0:return None
    if mode=="retry_switch":
        text=f"After the first switch you control #{n}. #{want} is still closer to the receiver's inside shoulder."
    else:
        text=f"The pass is still travelling. You now control #{n}. #{want} remains better placed to cover their #{info['receiver']}."
    return text+" w=request a switch | 5=stay with the current defender",("w","5")
def briefing(game,i):
    cfg=game["features"]["delayed_pass_switch"];cue=decision(game["decisions"],i,cfg["mode"],cfg["forecast"])
    if cue:return cue[0],"5",cue[1]
def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=SYSTEM),dict(role="user",content=cue[0])]
