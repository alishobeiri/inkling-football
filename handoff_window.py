"""Expose a short switching opportunity when a back is moving away from cover."""
from math import hypot

from closest_presser import BACK, METRES, geometry, messages as ordinary_handoff, recent_switches
from demonstration_scout import weights
from opponent_receiver import probabilities
from passing_targets import held_key
from player_context import ROLES
from switch_forecast import encode
from tactical_context import xy


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"]
    f=geometry(s)
    if f is None or "pressure" in s["sticky"]:
        return ordinary_handoff(game,index) if "pressure" in s["sticky"] else None
    recent=recent_switches(rows,index,s)
    active,other=f["active"],f["other"]
    if recent and active==f["closest"]:
        return ordinary_handoff(game,index)
    if f["role"] not in BACK or f["carrier"][0]>.20 or f["gap"][other]>6:
        return None
    mx,my=xy(s["ours"][active])
    ux,uy=xy(s["ours_direction"][active])
    flank=f["flank"]
    if flank:
        leaving=(flank*(my-f["centre"])*METRES<9 and flank*uy*METRES < -.12)
    else:
        leaving=(mx-f["line"])*METRES>-2.5 and ux*METRES>.14
    if not leaving or f["gap"][other]>f["gap"][active]+.65 or f["future"][other]>f["future"][active]:
        return None
    model=game["features"]["handoff_window"]
    x,mask=encode(s,rows[max(0,index-12):index])
    p=probabilities(x,mask,weights(model["path"],model["sha256"]))
    dest=int(p.argmax())
    teammate=f"#{other} {ROLES[s['ours_roles'][other]]}"
    target="our flank" if flank else "the back line"
    gap="is already closest to their carrier" if f["closest"]==other else "is closing to take over on the next touch"
    text=f"@ #{active} {ROLES[f['role']]} is leaving {target}. {teammate} {gap}. "
    if dest==other and p[dest]>=.50:
        text+="This switch is likely to reach that teammate now. "
    elif p[other]<.25:
        text+="A switch is unlikely to reach that teammate now. "
    else:
        text+="The switch destination is uncertain. "
    choices=[]
    if dest==other or p[other]>=.25:
        if active not in recent:
            choices.append(f"w=hand over the press now")
    choices.append(f"{f['cover']}=recover toward {target}")
    if held_key(s) and f["cover"]!="x":
        choices.append("x=release the held chase")
    if "sprint" in s["sticky"] and held_key(s):
        text+="Sprint and movement are held. "
    return [dict(role="system",content=game["features"]["closest_presser"]["system"]),
            dict(role="user",content=text+" | ".join(choices))]
