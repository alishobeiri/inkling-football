"""Present a short pass, a loft or a pause when an opponent blocks the goalkeeper."""
from math import hypot

from keeper_distribution import report as blocked
from tactical_context import xy


def report(state,advice):
    if blocked(state) is None:
        return None
    x,y=xy(state["ball"])
    opponents=[xy(p) for p,on in zip(state["theirs"],state["theirs_active"]) if on]
    px,py=min(opponents,key=lambda p:hypot(p[0]-x,p[1]-y))
    location="straight ahead" if abs(py-y)<.045 else "offset to one side"
    ball="at the goal line" if x<-.985 else "in the six-yard area"
    return (f"@ is the goalkeeper with the ball {ball}. The closest attacker is {location}. "
            "p=short distribution | h=loft upfield | 5=hold. "+advice)
