"""Offer a ground outlet when a defender running back has a clear route to an outfielder."""
from goalward_kick_context import offer as goalward
from pass_release_routes import route
from passing_targets import held_key
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres


SYSTEM = ("You control @. Our goal is to the left. Keep the ball safe on the first touch after winning it. "
          "If a teammate has a clear ground outlet, weigh playing it now against turning your body upfield. "
          "Use the running direction and pressure to judge the risk." + BALANCED_SUFFIX)


def menu(s, original):
    base = goalward(s,original,describe_loft=True)
    head = held_key(s)
    if not base or head not in UNIT:
        return
    option = route(s,head,"p")
    if not option or (not option["shirt"] or option["offside"] or option["room"]<3 or option["lane"]<2):
        return
    target = metres(s["ours"][option["shirt"]])
    # A pass deeper into the central goalmouth is ineligible even if the approximate lane looks open.
    if target[0]<-46.4 and abs(target[1])<7:
        return
    turn = "9" if s["ball"][1]<0 else "3"
    text = (base[0]+f" | p=short ground pass at the current aim, likely to our #{option['shirt']} "
            f"({option['role']}) {option['gain']:+.0f} m upfield. Nearest rival about {option['lane']:.1f} m "
            f"from the pass and {option['room']:.1f} m from the receiver")
    return text, dict(options=[original,turn,"p"],turn=turn,receiver=option["shirt"])
