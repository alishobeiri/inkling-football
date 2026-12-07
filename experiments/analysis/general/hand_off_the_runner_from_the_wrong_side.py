"""Give the nearest marker a handover decision when the runner blocks their route to goal."""
from math import dist

from defend_the_ball_carrier_at_the_box import opening
from defensive_switch import SWITCH_RULES
from outlet_pass_intent import pair
from phase_controls import keys_for
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import M,metres


SYSTEM=("You defend the left goal. @ is our closest outfielder to the runner but the runner is closer along "
        "the direct route to goal. Keeping control lets @ try to get back across that route. Switching lets the "
        "game control the current marker and assigns you another defender. Decide who should cover the next touch. "
        "Read the runner's separation and the position of the second defender. Choose one listed input. "
        +SWITCH_RULES+BALANCED_SUFFIX)


def menu(s,key):
    if key=="w" or s["possession"][0]!=1 or not s["active"]:
        return
    n=s["active"]
    who=s["possession"][1]
    runner=metres(s["theirs"][who])
    goal=(-M,0)
    goal_gap=dist(runner,goal)
    if goal_gap<.1:
        return
    axis=tuple((b-a)/goal_gap for a,b in zip(runner,goal))
    def setback(point):
        return sum((p-r)*v for p,r,v in zip(point,runner,axis))
    actor=metres(s["ours"][n])
    gap=dist(actor,runner)
    behind=-setback(actor)
    others=[(i,metres(p)) for i,p in enumerate(s["ours"]) if i and i!=n and s["ours_active"][i]]
    if not others or behind<=0:
        return
    closest,point=min(others,key=lambda z:dist(z[1],runner))
    other_gap=dist(point,runner)
    if other_gap<gap:
        return
    goal_side=[(dist(p,runner),j,p) for j,p in others if setback(p)>0]
    support="There is no outfield teammate between the runner and the goal along this route."
    if goal_side:
        distance,j,p=min(goal_side)
        support=(f'Our closest goal-side teammate #{j} is {distance:.1f} m from the runner '
                 f'and {setback(p):.1f} m ahead of him toward our goal.')
    future=dist(projected(s,"ours",n,4),projected(s,"theirs",who,4))
    action=keys_for(True,True,True)[key].replace("_"," ")
    return (f'Their #{who} is carrying toward our box, {goal_gap:.1f} m from goal. @ #{n} is our nearest marker, '
            f'{gap:.1f} m away and {behind:.1f} m behind him along the route to goal. At current velocities @ will '
            f'be {future:.1f} m away in 0.4 s. The nearest other outfielder is #{closest}, {other_gap:.1f} m away. '
            f'{support} {key}=keep control of #{n} and continue {action} | '
            f'w=hand #{n} back to the game and switch to the next defender')


def reconsider(game,t,usual,choose):
    s=game["decisions"][t]["state"]
    if not opening(game.setdefault("handoff_carry_memory",{}),t,s):
        return usual
    text=menu(s,usual)
    if text is None:
        return usual
    selected=choose(pair(SYSTEM,text))
    if selected not in (usual,"w"):
        raise ValueError("Unlisted handover input")
    game.setdefault("trailing_handoffs",[]).append(dict(tick=t,original=usual,key=selected,previous=s["active"]))
    return selected
