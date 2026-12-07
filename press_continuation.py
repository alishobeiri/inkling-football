"""Manage a supported high press across passes using the single-player native controls."""
from math import dist

from defensive_intent import high_trap
from tactical_context import direction, xy


def calls(rows,i):
    """Find the latest call and the start of a sequence of calls renewed on consecutive ticks."""
    latest = next((t for t in range(i-1,max(-1,i-34),-1) if rows[t].get("reply")=="b"),None)
    start = latest
    while start and rows[start-1].get("reply")=="B":
        previous = next((t for t in range(start-2,max(-1,start-12),-1) if rows[t].get("reply")=="b"),None)
        if previous is None or start-previous!=10:
            break
        start = previous
    return latest,start


def outlet(rows,i,last):
    s = rows[i]["state"]
    if (s["mode"]!="normal" or s["score"]!=rows[last]["state"]["score"] or s["possession"][0]==0
            or s["ball"][0]<.30 or not s["active"]):
        return None
    if s["possession"][0]==1:
        trap = high_trap(s)
        return (trap["outlet"],trap["screen"]) if trap else None
    # A backward or sideways pass can keep the trap alive while the ball briefly has no owner.
    if s["ball_direction"][0]<-.009:
        return None
    for j in range(i-1,max(last-1,i-8),-1):
        prev = rows[j]["state"]
        if prev["mode"]!="normal" or prev["possession"][0]==0:
            break
        if prev["possession"][0]==1:
            trap = high_trap(prev)
            if not trap or prev["active"]!=s["active"]:
                break
            shirt = trap["outlet"]
            receiver = xy(s["theirs"][shirt])
            ball = xy(s["ball"])
            midpoint = (ball[0]+receiver[0])/2,(ball[1]+receiver[1])/2
            me = xy(s["ours"][s["active"]])
            return shirt,"x" if dist(midpoint,me)*54.4<.8 else direction(midpoint,me)
    return None


def briefing(game,i):
    rows = game["decisions"]
    s = rows[i]["state"]
    held = "team_pressure" in s["sticky"]
    if not held and (not i or rows[i-1].get("reply")!="B"):
        return None
    last,start = calls(rows,i)
    if last is None:
        return None
    age = i-last
    route = outlet(rows,i,last) if i-start < 30 else None
    if held:
        if not route:
            return "The high press has ended. B=release teammate pressure",("B",),"exit"
        if age>=9:
            return "Release the button before deciding whether to renew. B=release teammate pressure",("B",),"refresh"
        shirt,key = route
        return (f"Press is on. {key}=screen their #{shirt} | B=abandon the press",
                (key,"B"),"screen")
    if age==10 and route and i-start<30 and outlet(rows,i-1,last):
        shirt,key = route
        return (f"Still covered high upfield. b=renew the press | {key}=drop the press and screen their #{shirt}",
                ("b",key),"renew")
    return None


def messages(game,i):
    if cue:=briefing(game,i):
        return [dict(role="system",content=game["features"]["defensive_intent"]["system"]),
                dict(role="user",content=cue[0])]
