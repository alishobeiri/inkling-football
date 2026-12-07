"""Describe the actual control state when a pass preview appears during a wind-up."""
from math import dist

from offside_attempt import initial_request
from outlet_windup import windup
from pass_length import messages as ordinary
from passing_targets import held_key
from sampling_protocol import MENU_SUFFIX, displayed_keys
from shot_preparation import metres

SYSTEM=("You control @. We attack right and defend the left goal. A pass button requests a kick. "
        "Until foot contact the held direction can change where it goes. Read the pressure on the passer "
        "and the space a receiver would have for the next touch. Choose one displayed button."+MENU_SUFFIX)
NAMES={"h":"lob","l":"long ground pass","p":"short ground pass"}
DIRECTION=dict(zip("63214789",("right","down-right","down","down-left","left","up-left","up","up-right")))


def pending(rows,i):
    state=rows[i]["state"]
    n=state["active"]
    if not n or state["ball"][0]>=0 or state["mode"]!="normal" or state["possession"]!=[0,n]:return
    for j in range(i-1,max(i-15,-1),-1):
        row=rows[j];previous=row["state"]
        if (previous["active"]!=n or previous["possession"]!=[0,n] or previous["score"]!=state["score"]
                or previous["mode"]!="normal"):return
        if row["reply"]=="s":return
        if row["reply"] in NAMES and initial_request(rows,j):
            if windup([r["state"] for r in rows[j:i+1]],n):
                return j,row["reply"]
            return


def messages(game,i):
    pair=ordinary(game,i)
    if not pair:return
    rows=game["decisions"];prior=pending(rows,i)
    if prior is None:return pair
    j,requested=prior;s=rows[i]["state"]
    head=held_key(s)
    if head not in DIRECTION:return pair
    me=metres(s["ours"][s["active"]])
    gap=min(dist(me,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
    buttons=displayed_keys(pair[1]["content"],NAMES)
    text=(f"@ #{s['active']} requested a {NAMES[requested]} {(i-j)/10:.1f} s ago and still has the ball. "
          f"Held direction is {DIRECTION[head]}. Nearest opponent to @ is {gap:.0f} m away. "
          "The receiver depends on the direction at foot contact. "
          +" | ".join(f"{k}=press {NAMES[k]}"+(" again" if k==requested else "") for k in buttons))
    return [dict(role="system",content=game["features"]["pass_length"]["pending_contact_system"]),dict(role="user",content=text)]
