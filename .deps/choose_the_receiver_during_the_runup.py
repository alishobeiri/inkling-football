"""Show the taker who can receive the queued ground pass and what each can do next."""
from math import dist

from balance_the_free_kick_labels import reconsider as numbered_kick
from choose_the_ground_restart import opening
from confirmed_receiver_cover import clearance
from outlet_pass_intent import pair
from phase_controls import keys_for
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction


GUIDE = ("You are @ taking a free kick. You have already requested a ground pass. Before your foot "
         "hits the ball, the direction you hold helps select the receiver. You attack right. Compare "
         "the forward runner's head start with the nearby teammate's space and next pass. Protect "
         "against interceptions and look for a way forward. Choose one numbered plan for this input."
         + BALANCED_SUFFIX)
NAMES = keys_for(True,True,True)


def receiver(s, shirt, opponents):
    ball = metres(s["ball"])
    point = metres(s["ours"][shirt])
    future = projected(s,"ours",shirt,6)
    next_rivals = [projected(s,"theirs",j,6) for j in opponents]
    lane = min(clearance(ball,point,metres(s["theirs"][j])) for j in opponents)
    room = min(dist(r,future) for r in next_rivals)
    # The possible next ball starts at the receiver. Include the receiving position in the offside line.
    offside_line = max(0,future[0],sorted(r[0] for r in next_rivals)[-2])
    next_passes = []
    for j,on in enumerate(s["ours_active"]):
        if not on or j in (0,shirt,s["active"]):
            continue
        p = projected(s,"ours",j,6)
        gain = p[0]-future[0]
        if gain>=4 and p[0]<=offside_line and dist(future,p)<=22 and min(clearance(future,p,r) for r in next_rivals)>=2:
            next_passes.append((gain,j))
    onward = "no clear forward ground pass within 22 m"
    if next_passes:
        gain, target = max(next_passes)
        onward = f'open next pass to #{target}, {gain:.0f} m forward'
    return (f'#{shirt} gains {point[0]-ball[0]:+.0f} m, pass lane clearance {lane:.0f} m, '
            f'nearest opponent in 0.6 s {room:.0f} m, {onward}')


def steer(game, t, key, choose):
    plan = game.get("pending_restart_aim")
    if not plan:
        return key
    s = game["decisions"][t]["state"]
    if (s["mode"]!="free_kick" or s["active"]!=plan["taker"] or s["score"]!=plan["score"]
            or not all(s["ours_active"][j] for j in (plan["forward"],plan["outlet"]))):
        del game["pending_restart_aim"]
        return key
    target = direction(metres(s["ours"][plan["outlet"]]),metres(s["ball"]))
    if target==key or target=="5":
        return key
    opponents = [j for j,on in enumerate(s["theirs_active"]) if on]
    introduction = (f'Our score {s["score"][0]}–{s["score"][1]}. Ground pass queued. '
                    f'Forward runner {receiver(s,plan["forward"],opponents)}. '
                    f'Nearby support {receiver(s,plan["outlet"],opponents)}. ')
    usual = f'leave the kick to the usual controls, currently {NAMES[key].replace("_"," ")}'
    support = f'aim {NAMES[target].replace("_"," ")} toward #{plan["outlet"]} for this kick'
    votes = []
    for a,b in (("1","2"),("2","1")):
        answer = choose(pair(GUIDE,f'{introduction}{a}={usual} | {b}={support}'))
        votes.append({a:key,b:target}[answer])
    selected = target if all(v==target for v in votes) else key
    game.setdefault("restart_aim_choices",[]).append(dict(tick=t,start=plan["start"],original=key,key=selected,
        target=target,taker=plan["taker"],forward=plan["forward"],outlet=plan["outlet"],votes=votes))
    if selected==key:
        del game["pending_restart_aim"]
    return selected


def reconsider(game,t,usual,choose):
    key = numbered_kick(game,t,usual,choose)
    kinds = game.get("numbered_kick_choices",[])
    if kinds and kinds[-1]["tick"]==t and key=="p":
        offer = opening(game["decisions"],t,kinds[-1]["original"])
        game["pending_restart_aim"] = dict(start=t,score=game["decisions"][t]["state"]["score"],
            **{k:offer[k] for k in ("taker","forward","outlet")})
        return key
    return steer(game,t,key,choose)
