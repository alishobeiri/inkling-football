"""Keep a deliberately aimed short support pass on its intended heading through contact."""
from math import dist, hypot
import re

from moving_offside import projection
from onside_passing import margin
from onside_support import briefing as support_choice
from passing_targets import held_key
from phase_controls import keys_for, options
from sampling_protocol import MENU_SUFFIX, displayed_keys
from tactical_context import xy

SYSTEM=("You already pressed short pass toward a teammate in support. The ball can stay at @'s feet "
        "through the wind-up. Changing direction before contact can send it to someone else. "
        "When your receiver is still onside, hold the original aim until the ball leaves. "
        "Choose one displayed button."+MENU_SUFFIX)


def named_pass(game,i):
    if game["decisions"][i].get("reply")!="p":
        return None
    cue=support_choice(game,i)
    if not cue or "p=play to onside support" not in cue[0] and not cue[0].startswith("You have turned"):
        return None
    return int(re.search(r"support #(\d+)",cue[0],re.I)[1])


def queue(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if n<=0 or s["mode"]!="normal" or s["possession"] not in ([0,n],[-1,-1]):
        return None
    if dist(xy(s["ours"][n]),xy(s["ball"]))*54.4>4:
        return None
    for j in range(i-1,max(-1,i-16),-1):
        r=rows[j];z=r["state"];after=rows[j+1]["state"]
        if z["active"]!=n or z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"] not in ([0,n],[-1,-1]):
            break
        v=xy(after["ball_direction"])
        if after["possession"][0]==-1 and hypot(*v)*54.4>.85 and dist(v,xy(z["ball_direction"]))*54.4>.5:
            break
        key=r.get("reply")
        if key in ("h","l","s"):break
        if key=="p":
            who=named_pass(game,j)
            if who is None:continue
            aim=held_key(z)
            if aim and s["ours_active"][who] and max(margin(s,who),projection(s,who,2))<=0:
                return aim,who
            break
    return None


def briefing(game,i):
    from player_context import messages_at
    fs=game["features"].copy();fs.pop("support_followthrough")
    original=dict(game,features=fs)
    pending=queue(original,i)
    if not pending:return None
    aim,who=pending
    text=messages_at(original,i)[-1]["content"]
    keys=displayed_keys(text,keys_for(*options(fs)))
    usual=text.split("preference is ",1)[1][0] if "preference is " in text else next(iter(keys))
    head=held_key(game["decisions"][i]["state"])
    hold="5" if head==aim else aim
    if usual==hold or usual==aim:
        return None
    return (f"You have queued a short pass to onside #{who}. The ball is still within playing reach. "
            f"{usual}={keys[usual].replace('_',' ')} | {hold}=keep the pass aimed at #{who} through contact",
            usual,(usual,hold))


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["support_followthrough"]["system"]),dict(role="user",content=cue[0])]
