"""Compare two actual passing buttons, their launch risks and the receiver reached in play."""
from pathlib import Path
import sys

from check_pass_before_challenge import KICKS,OUT as FORECAST,vector
from fit_clean_win_value import probability
from fit_incoming_receiver import sources
from offside_attempt import initial_request
from pass_release_routes import route
from passing_targets import held_key
from probe_incoming_receiver_policy import engine
from probe_kick_or_escape import main as compare
from sampling_protocol import MENU_SUFFIX

OUT=FORECAST/"short-ground-outlet"
SYSTEM=("You control @ in your own half. Pick a pass that can leave your boot before the challenger arrives "
        "and can reach a teammate safely. Check which receiver each button is likely to select. Compare the "
        "defenders on the route and at the receiver. Keep a useful longer pass when its landing point is safe. "
        "Choose one displayed button."+MENU_SUFFIX)
METHOD=("On a risky long or high pass request, show the same-heading short ground pass when it projects to "
        "an onside outfield teammate with some room and a clear lane. Report observational physical release "
        "rates separately from destination geometry for both buttons. Test up to three sampled openings per "
        "hard game and let both continuations react independently for fifteen seconds. Require five changed "
        "requests, more teammate outlets, no additional own-half losses or goals conceded, and no lower goal "
        "difference in two unrelated groups before a full-match test.")


def offer(rows,i,key,model):
    s=rows[i]["state"];n=s["active"]
    if key not in ("l","h") or not n or s["ball"][0]>=0 or not initial_request(rows,i):return
    heading=held_key(s)
    if not heading:return
    x=vector(rows,i,key);long_prob=float(probability(x,model["chosen"]))
    if long_prob>=model["cut"]:return
    short=route(s,heading,"p");long=route(s,heading,key)
    if not short or not long or not short["shirt"] or short["offside"] or short["room"]<2 or short["lane"]<1:return
    xs=vector(rows,i,"p");short_prob=float(probability(xs,model["chosen"]))
    def describe(button,r,p):
        risk="possible offside" if r["offside"] else "onside forecast"
        return (f"{button}={KICKS[button]} toward #{r['shirt']}, {r['gain']:+.0f} m upfield, {risk}, "
                f"lane {r['lane']:.1f} m, receiver space {r['room']:.1f} m, kick release {round(p*10)*10}%")
    opts=[describe(key,long,long_prob),describe("p",short,short_prob)]
    if (n+s["steps_left"])%2:opts.reverse()
    text=(f"@ #{n}, own half, nearest opponent {x[2]:.1f} m. Kick release = fraction of similar passes "
          "actually kicked within 1.5 s before another player touches the ball. Lane = nearest defender "
          "to the projected route. "+" | ".join(opts))
    return text,dict(original=key,alternative="p",options=[key,"p"],long_target=long["shirt"],short_target=short["shirt"])


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],OUT,SYSTEM,offer,model_path=FORECAST/"heads.json",observe_possession=True)
    else:
        archive=sources()
        compare(OUT,SYSTEM,METHOD,__file__,{"development":archive["train"][80:140],"confirmation":archive["held"][:60]},True)
