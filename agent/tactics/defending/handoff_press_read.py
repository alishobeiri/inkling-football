"""Let the newly controlled defender choose a short press or an inside recovery run."""
from math import dist
from pressure_controls import PRESSURE_RULES
from sampling_protocol import MENU_SUFFIX
from tactical_context import direction, xy

METRES = 54.4
SYSTEM = ("We defend the left goal. You control the defender marked @. When control changes, "
          "press if you can reach their carrier and have cover. If they can play through you, "
          "recover between the ball and goal. The press offered here lasts one tick. "
          + PRESSURE_RULES + MENU_SUFFIX)

def opening(rows, i):
    s = rows[i]["state"]
    team, carrier = s["possession"]
    n = s["active"]
    if i == 0 or team != 1 or not carrier or not n or s["mode"] != "normal" or s["ball"][0] > .12:
        return None
    # Sometimes the game hands over control while the receiving attacker is still waiting for the pass.
    for j in range(i, max(0, i-4), -1):
        p = rows[j-1]["state"]
        if p["mode"] != "normal" or p["score"] != s["score"]:
            return None
        if p["active"] != n:
            break
        if p["possession"][0] != -1:
            return None
    else:
        return None
    me = xy(s["ours"][n])
    runner = xy(s["theirs"][carrier])
    velocity = xy(s["theirs_direction"][carrier])
    ours = xy(s["ours_direction"][n])
    projected = tuple(x+3*v for x,v in zip(runner, velocity))
    future_me = tuple(x+3*v for x,v in zip(me, ours))
    gap = min(dist(me,runner), dist(future_me,projected))*METRES
    if gap > 7:
        return None
    other = [xy(q) for k,(q,on) in enumerate(zip(s["ours"],s["ours_active"])) if k not in (0,n) and on]
    closest = min((dist(q,projected)*METRES for q in other), default=120)
    covers = sum(q[0] < runner[0] and abs(q[1]-runner[1])*METRES < 10 for q in other)
    # Run diagonally toward the inside shoulder instead of following the carrier out wide.
    goal = (-1.,0.)
    length = max(.01,dist(projected,goal))
    point = tuple(x+(g-x)*.095/length for x,g in zip(projected,goal))
    back = direction(point,future_me)
    if back=="5":back="x"
    return dict(shirt=n,carrier=carrier,gap=gap,other=closest,covers=covers,back=back,
                manual=rows[j-1].get("reply")=="w",transfer=j,depth=(runner[0]+1)*METRES)

def briefing(game,i):
    rows=game["decisions"];s=rows[i]["state"]
    if i and rows[i-1].get("reply")=="c" and "pressure" in s["sticky"] and opening(rows,i-1):
        return "The one-tick challenge has ended. C=release pressure","C",("C",)
    f=opening(rows,i)
    if f is None:return None
    k=f["back"]
    cover=("another defender covers the inside lane" if f["covers"] else "the inside lane has no outfield cover")
    nearer="a teammate is closer" if f["other"]+1.5<f["gap"] else "you can challenge first" if f["gap"]+1.5<f["other"] else "a teammate is about as close"
    distance="within tackling distance" if f["gap"]<=2.5 else "a few metres away"
    text=(f"You now control #{f['shirt']}. Their #{f['carrier']} is {distance}, {nearer}, and {cover}. "
          f"c=press their carrier for one tick | {k}=run goal-side and cover")
    return text,k,("c",k)

def messages(game,i):
    result=briefing(game,i)
    if result:
        return [dict(role="system",content=game["features"]["handoff_press_read"]["system"]),
                dict(role="user",content=result[0])]
