"""Give one defender a choice between tracking a live run and tackling the passer."""
from math import dist

from tactical_context import direction,xy

METRES=54.4


def read(s,*,runner=None):
    side,carrier=s["possession"]
    n=s["active"]
    if side!=1 or not carrier or not n or s["mode"]!="normal" or s["ball"][0]>.1 or s["ball"][2]>1.35:
        return None
    ball=xy(s["ball"])
    me=xy(s["ours"][n])
    gap=dist(ball,me)*METRES
    if gap>(6 if runner is None else 12):
        return None
    teammates=[xy(p) for k,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and k not in (0,n)]
    if not teammates:
        return None
    line=min(0,ball[0],sorted(p[0] for k,p in enumerate(s["ours"]) if s["ours_active"][k])[1])
    options=[]
    for k,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if k in (0,carrier) or not on or runner is not None and k!=runner:
            continue
        target=xy(p)
        vx,vy=xy(s["theirs_direction"][k])
        if vx*METRES>=-.18 or not line<=target[0]<=ball[0]+.025 or not 4<=dist(target,ball)*METRES<=20:
            continue
        reach=dist(target,me)*METRES
        if reach>(8 if runner is None else 10):
            continue
        goal_side=[q for q in teammates if q[0]<=target[0]+.012]
        covered=bool(goal_side) and min(dist(q,target) for q in goal_side)*METRES<=3.5
        if runner is not None and covered:
            continue
        # Prefer an uncovered, reachable runner. The model still chooses whether to follow him.
        options.append((covered,reach,k,(target[0]+3*vx-.026,target[1]+3*vy)))
    if not options:
        return None
    covered,_,k,track=min(options)
    mark="x" if dist(me,track)*METRES<.75 else direction(track,me)
    protect=(ball[0]-.065,ball[1]*.85)
    shape="x" if dist(me,protect)*METRES<1 else direction(protect,me)
    return dict(runner=k,mark=mark,shape=shape,covered=covered,gap=gap,
                helper=min(dist(q,ball) for q in teammates)*METRES+1<gap,
                exposed=dist(ball,xy(s["theirs"][carrier]))*METRES>=1.1)


def situation(rows,i):
    s=rows[i]["state"]
    # Re-assess the same runner when the preceding observed choices consistently tracked him.
    for j in range(i-1,max(-1,i-11),-1):
        z=rows[j]["state"]
        if z["score"]!=s["score"] or z["possession"]!=s["possession"] or z["active"]!=s["active"] or z["mode"]!="normal":
            break
        if j and z["steps_left"]%6 and rows[j-1]["state"]["possession"]==z["possession"] and rows[j-1]["state"]["active"]==z["active"]:
            continue
        start=read(z)
        if not start or rows[j].get("reply")!=start["mark"]:
            continue
        shirt=start["runner"]
        if all((f:=read(rows[t]["state"],runner=shirt)) and rows[t].get("reply")==f["mark"] for t in range(j+1,i)):
            if follow:=read(s,runner=shirt):
                return follow
    if i and s["steps_left"]%6 and rows[i-1]["state"]["possession"]==s["possession"] and rows[i-1]["state"]["active"]==s["active"]:
        return None
    return read(s)


def briefing(game,i):
    rows=game["decisions"]
    s=rows[i]["state"]
    if "pressure" in s["sticky"]:
        last=next((j for j in range(i-1,max(i-5,-1),-1) if rows[j].get("reply")=="c"),None)
        if (last is not None and i-last<4 and s["mode"]=="normal" and s["active"]==rows[last]["state"]["active"]
                and s["possession"]==rows[last]["state"]["possession"] and s["score"]==rows[last]["state"]["score"]):
            return "Challenge in progress. 5=continue | C=stop the challenge",("5","C"),"held"
        return "End the challenge. C=release pressure",("C",),"release"
    if s["mode"]!="normal" or s["possession"][0]!=1 or not s["active"] or s["ball"][0]>.1:
        return None
    f=situation(rows,i)
    if not f:
        return None
    intro=(f"Their #{s['possession'][1]} carries. Touch {'away from his feet' if f['exposed'] else 'close to his feet'}. "
           f"@ is {'within 3 m' if f['gap']<=3 else '3 to 6 m away' if f['gap']<=6 else 'over 6 m away'}. "
           f"{'A teammate is closer to the ball' if f['helper'] else '@ can reach the ball about as soon as our help'}. "
           f"Their #{f['runner']} runs toward goal, {'covered by our goal-side teammate' if f['covered'] else 'no close goal-side cover'}. ")
    actions={f["shape"]:"protect the inside lane",f["mark"]:f"track #{f['runner']} goal-side"}
    if f["shape"]==f["mark"]:
        actions[f["mark"]]+=" and protect the inside"
    if f["gap"]<=6:
        actions["c"]="press the ball carrier"
    if len(actions)<2:
        return None
    order=list(actions)
    if (s["steps_left"]+s["active"])%2:
        order.reverse()
    return intro+" | ".join(f"{k}={actions[k]}" for k in order),tuple(order),f


def messages(game,i):
    if cue:=briefing(game,i):
        return [dict(role="system",content=game["features"]["mark_or_press"]["system"]),
                dict(role="user",content=cue[0])]
