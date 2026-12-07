"""Describe and measure wide runs, open-play lofted crosses, and central finishes."""
from itertools import chain
from math import dist, hypot

from passing_targets import held_key, receiver_on_heading, receivers
from tactical_context import KEYS, direction, lane_gap, xy


CROSS_GUIDE = ("Attack the right goal. A winger can run down either touchline and cross to a central "
               "striker. Aim inward on one turn, then h plays a lofted cross on that heading. "
               "When control switches, check who @ is. Meet the delivery and use s for a clear finish.")


def wide_delivery(row):
    s = row["state"]
    x,y = s["ball"][:2]
    return (row.get("action") == "high_pass" and s["mode"] == "normal" and
            s["possession"] == [0,s["active"]] and x >= .48 and abs(y) >= .17)


def central(pos):
    return pos[0] >= .62 and abs(pos[1]) <= .18


def report(game, index):
    rows = game["decisions"]
    row = rows[index]
    s = row["state"]
    settings = game["features"]["crossing"]
    striker_first = isinstance(settings,dict) and settings.get("striker_first")
    n = s["active"]
    if s["mode"] != "normal" or n == 0:
        return None
    t,owner = s["possession"]
    me = xy(s["ours"][n])
    ball = xy(s["ball"])
    if t != 1 and central(s["ours"][n]) and hypot(me[0]-ball[0],me[1]-ball[1]) < .13:
        for old in reversed(rows[max(0,index-40):index]):
            os = old["state"]
            if (row["frame"]-old["frame"] > 45 or os["mode"] != "normal"
                    or os["score"] != s["score"] or os["possession"][0] == 1):
                break
            if wide_delivery(old) and os["active"] != n:
                gap = hypot(ball[0]-me[0],ball[1]-me[1])
                vx,vy = xy(s["ball_direction"])
                meet = direction((ball[0]+2*vx,ball[1]+2*vy),me)
                if t == 0 and owner == n or gap < .065 and s["ball"][2] < 2.6:
                    return f"@ is central at the end of our cross. s=shoot now from the delivery | {meet}=take another touch"
                if t == -1:
                    return f"Our lofted cross is arriving in the middle. {meet}=meet the ball for a finish | 5=hold this run"
                break
    if t != 0 or owner != n or "pressure" in s["sticky"] or "team_pressure" in s["sticky"]:
        return None
    raw_x,raw_y=s["ours"][n]
    if raw_x < .15 or abs(raw_y)<.105 or (raw_x>.67 and abs(raw_y)<.17):
        return None
    opponents = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    if not opponents:
        return None
    line = sorted((p[0] for p in opponents),reverse=True)
    onside = max(0,s["ball"][0],line[1] if len(line)>1 else 1)
    prior = rows[index-1]["state"] if index else None
    _,_,targets = receivers(s,prior)
    runners = []
    for i,x,y in targets:
        if i==0 or s["ours"][i][0]>onside+.002 or x<.32 or abs(y)>.27:
            continue
        room=min(hypot(ox-x,oy-y) for ox,oy in opponents)
        if room < .038:
            continue
        centrality = -abs(y) + .55*(x-.6)
        role = s["ours_roles"][i]
        runners.append((centrality+min(.15,room)+(.11 if role==9 else 0),i,x,y))
    if not runners:
        return None
    if striker_first:
        strikers = [r for r in runners if s["ours_roles"][r[1]]==9]
        if strikers:
            runners = strikers
    _,i,rx,ry = max(runners)
    target = "striker" if s["ours_roles"][i]==9 else "central runner"
    held = held_key(s)
    if raw_x>=.49 and abs(raw_y)>=.17 and rx>=.62 and abs(ry)<.25 and abs(ry-me[1])>.11:
        aim=direction((rx,ry),me)
        if striker_first:
            headings=[key for key in KEYS if receiver_on_heading(*me,targets,key,.16)[0]==i]
            if not headings:
                return None
            turn = KEYS.index(aim)
            aim = min(headings,key=lambda k:min((KEYS.index(k)-turn)%8,(turn-KEYS.index(k))%8))
        if aim==held:
            return f"@ is wide, facing the onside {target} in the box. h=lob the cross now | 6=carry farther along the wing"
        return f"@ has a crossing angle to the onside {target} in the middle. {aim}=aim inward at the runner before crossing | 6=carry along the wing"
    if raw_x>.75 or rx<me[0]-.10:
        return None
    if abs(raw_y)>=.17:
        if lane_gap(me,(me[0]+.13,me[1]),opponents) < .07:
            return None
        if held == "6" and "sprint" not in s["sticky"]:
            return "The wing is open and a teammate is making a central run. r=accelerate down the wing for the cross | 6=carry down the wing at normal pace"
        return "The wing is open and a teammate is making a central run. 6=carry down the wing to create a crossing angle | 5=maintain current controls"
    wide = direction((min(.88,me[0]+.16), .42 if me[1]>0 else -.42),me)
    tip=(me[0]+.10,me[1]+(.12 if me[1]>0 else -.12))
    if lane_gap(me,(me[0]+.13,me[1]*.5),opponents)<.065 and lane_gap(me,tip,opponents)>.08:
        return f"The middle is crowded with space outside. {wide}=take the ball onto the wing to set up a cross | 6=advance through the middle"
    return None


def crossing_events(game):
    """Stop credit at a restart, opposition possession, a goal, or the end of the delivery."""
    events = []
    pending = None
    rows = game["decisions"]
    terminal = {"state": game["final_state"], "frame": game["frames"]}
    for row in chain(rows, (terminal,)):
        s,frame = row["state"],row["frame"]
        side,owner = s["possession"]
        if pending:
            if s["score"] != pending["score"]:
                if s["score"][0] > pending["score"][0] and "shot" in pending:
                    pending["goal"] = frame
                pending = None
            elif s["mode"] != "normal" or side == 1 or frame-pending["cross"] > 50:
                pending = None
            elif side == 0 and owner != pending["winger"] and "recipient" not in pending:
                if central(s["ours"][owner]):
                    pending.update(recipient=owner,received=frame)
                else:
                    pending = None
            if pending and row.get("action")=="shot" and s["active"]!=pending["winger"] and central(s["ours"][s["active"]]):
                if side==0 and owner==s["active"] or side==-1 and dist(xy(s["ours"][s["active"]]),xy(s["ball"]))<.09:
                    pending.setdefault("shot",frame)
                    if "ours_roles" in s:
                        pending.setdefault("finisher_role",s["ours_roles"][s["active"]])
        if wide_delivery(row) and (not pending or pending["winger"] != s["active"] or "recipient" in pending):
            pending = dict(cross=frame,winger=s["active"],score=s["score"])
            events.append(pending)
    return events


def crossing_stats(game):
    events = crossing_events(game)
    return dict(attempts=len(events), central_receipts=sum("received" in e for e in events),
                central_shot_attempts=sum("shot" in e for e in events), goals=sum("goal" in e for e in events))
