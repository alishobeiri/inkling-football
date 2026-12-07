"""Show the second defender a reachable pass lane while a teammate engages the carrier."""
from math import dist

from outlet_pass_intent import pair
from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import M, metres
from tactical_context import direction


NAME = "cover-pass-behind-presser"
GUIDE = ("You defend the left goal in 11v11. @ is your controlled outfielder. A different teammate "
         "is already closing the opponent on the ball. Read the threat of a shot and of a pass behind "
         "that teammate. Aiming into the pass lane can intercept it while the teammate challenges. "
         "Keep your previous movement if the direct route to goal needs you more. Choose one listed input."
         + BALANCED_SUFFIX)
NAMES = keys_for(True, True, True)
WINDOW = 6
COOLDOWN = 60


def foot(p, a, b, low=0., high=1.):
    dx, dy = b[0]-a[0], b[1]-a[1]
    scale = dx*dx+dy*dy
    fraction = ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/max(.001,scale)
    t = max(low, min(high, fraction))
    return a[0]+t*dx, a[1]+t*dy


def offer(s, usual, tracking=None):
    n = s["active"]
    side, carrier = s["possession"]
    if (s["mode"] != "normal" or s["score"][1] or n <= 0 or side != 1 or carrier <= 0 or
            s["ball"][0] > -.12 or s["ball"][2] > 1.5 or usual not in (*UNIT,"5") or
            "pressure" in s["sticky"] or "team_pressure" in s["sticky"]):
        return
    if tracking and (tracking["active"] != n or tracking["carrier"] != carrier):
        return
    a = metres(s["theirs"][carrier])
    me = metres(s["ours"][n])
    allies = [j for j,on in enumerate(s["ours_active"]) if on and j not in (0,n)]
    opponents = [j for j,on in enumerate(s["theirs_active"]) if on and j not in (0,carrier)]
    if not allies or sum(s["ours_active"]) < 2:
        return
    gap = dist(me,a)
    helper_gap, helper = min((dist(metres(s["ours"][j]),a),j) for j in allies)
    if not (4 <= gap <= 20 and helper_gap <= min(6,gap-1.5)):
        return
    if tracking and tracking["helper"] != helper:
        return
    origin = projected(s,"theirs",carrier,3)
    helper_future = dist(projected(s,"ours",helper,3), origin)
    if helper_future > helper_gap+.3 or helper_gap > 3 and helper_gap-helper_future < .3:
        return
    line = min(0, metres(s["ball"])[0], sorted(metres(p)[0] for p,on in zip(s["ours"],s["ours_active"]) if on)[1])
    remaining = [projected(s,"ours",j,4) for j in allies if j != helper]
    goal = (-M,0.)
    carry_to_goal = dist(a,goal)
    choices = []
    for j in opponents:
        if tracking and j != tracking["receiver"]:
            continue
        now = metres(s["theirs"][j])
        if now[0] < line-.01:
            continue
        target = projected(s,"theirs",j,4)
        length = dist(origin,target)
        if not (5 <= length <= 27 and abs(target[1]) < 23 and
                carry_to_goal-dist(target,goal) >= 3 and target[0]+M <= 36):
            continue
        block = foot(me,origin,target,.27,.82)
        reach = dist(me,block)
        if not 1 <= reach <= 6:
            continue
        # A defender near the passer can press without covering the downstream lane.
        clear = min((dist(p,foot(p,origin,target,.27,1)) for p in remaining), default=30.)
        if clear < 2:
            continue
        key = direction(block,me)
        if key == usual or usual == "5" and held_key(s) == key or key not in UNIT:
            continue
        u = UNIT.get(usual if usual != "5" else held_key(s), (0.,0.))
        v = UNIT[key]
        def after(vector):
            return dist((me[0]+1.5*vector[0],me[1]+1.5*vector[1]),block)
        if after(u)-after(v) < .65:
            continue
        choices.append((dist(target,goal),reach,j,key,clear))
    if not choices:
        return
    receiver_goal, reach, receiver, key, clear = min(choices)
    goal_line_gap = dist(me,foot(me,a,goal))
    return dict(active=n, carrier=carrier, helper=helper, receiver=receiver, original=usual, alternative=key,
                helper_gap=helper_gap, helper_future=helper_future, gap=gap, reach=reach,
                clear=clear, carrier_goal=carry_to_goal, receiver_goal=receiver_goal, goal_line_gap=goal_line_gap)


def context(cue):
    return (f'@ #{cue["active"]} is {cue["gap"]:.1f} m from their ball carrier #{cue["carrier"]}. '
            f'Our #{cue["helper"]} is {cue["helper_gap"]:.1f} m from the carrier, projected '
            f'{cue["helper_future"]:.1f} m in 0.3 s. The carrier is {cue["carrier_goal"]:.0f} m from goal. '
            f'@ is {cue["goal_line_gap"]:.1f} m from the direct shooting line. Their onside #{cue["receiver"]} '
            f'is moving or standing {cue["receiver_goal"]:.0f} m from goal. Other covering teammates are '
            f'at least {cue["clear"]:.1f} m from the projected passing lane. @ can step into it '
            f'{cue["reach"]:.1f} m away. ')


def request(cue, choose):
    usual, other = cue["original"], cue["alternative"]
    before, cover = "keep "+NAMES[usual].replace("_"," "), "cut the pass, move "+NAMES[other].replace("_"," ")
    votes = []
    for a,b in (("1","2"),("2","1")):
        reply = choose(pair(GUIDE,context(cue)+f'{a}={before} | {b}={cover}'))
        votes.append({a:usual,b:other}[reply])
    return (other if votes==[other,other] else usual), votes


def reconsider(game, t, key, choose):
    memory = game.setdefault("lane_cover_memory", {})
    plan = memory.get("tracking")
    if plan and t-plan["tick"] >= WINDOW:
        memory.pop("tracking")
        plan = None
    if not plan and t < memory.get("next",0):
        return key
    cue = offer(game["decisions"][t]["state"],key,plan)
    if not cue:
        memory.pop("tracking",None)
        return key
    picked, votes = request(cue, choose)
    if plan is None:
        memory["next"] = t+COOLDOWN
    if picked != key and plan is None:
        memory["tracking"] = dict(tick=t, **{k:cue[k] for k in ("active","carrier","receiver","helper")})
    if picked == key:
        memory.pop("tracking",None)
    game.setdefault("lane_cover_choices",[]).append(dict(tick=t, start=plan["tick"] if plan else t,
                                                      key=picked, votes=votes, **cue))
    return picked
