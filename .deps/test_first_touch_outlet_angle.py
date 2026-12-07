"""Compare a first-touch run toward a usable outlet before the player has requested a pass."""
from pathlib import Path
import sys

from check_pass_before_challenge import OUT as FORECAST,vector
from fit_clean_win_value import probability
from fit_incoming_receiver import sources
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from probe_incoming_receiver_policy import engine
from probe_kick_or_escape import main as compare
from regain_first_heading import exits
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT

OUT=FORECAST/"first-touch-outlet-angle"
SYSTEM=("You control @ on his first touch in your own half. Compare the run he has planned with a "
        "first touch that opens a ground pass. Keep a useful running lane. If the challenger can catch "
        "you, try to leave him on the far shoulder while facing an onside teammate. Choose one displayed button."
        +MENU_SUFFIX)
METHOD=("At the first observed tick an outfielder owns the ball under pressure in our half, before any "
        "planned kick, compare his actual movement with a first-touch angle that offers both running room "
        "and a projected onside ground outlet. An observational release estimate for a hypothetical immediate "
        "short pass selects candidates. Sample all eligible opening types without using future state. Test "
        "at most three separated openings per game. Recheck native state on the responsive fifteen-second "
        "trajectories. Require at least five changed choices, fewer own-half losses, no additional concessions "
        "and at least the original goal difference in two independent cohorts before full matches.")


def offer(rows,i,key,model):
    s=rows[i]["state"];n=s["active"]
    if (not n or key not in "123456789rRx" or s["ball"][0]>=0 or s["mode"]!="normal" or s["ball"][2]>1.5 or
            s["possession"]!=[0,n] or rows[i-1]["state"]["possession"]==[0,n]):return
    x=vector(rows,i,"p");chance=float(probability(x,model["chosen"]))
    if x[2]>3 or chance>=model["cut"]:return
    _,_,space,outlets=exits(s)
    viable=[k for k in outlets if k in space and space[k]>=2.5]
    if not viable:return
    def quality(k):
        r=outlets[k]
        return min(space[k],7)+.45*min(r["lane"],5)+.25*min(r["room"],7)+.025*max(-15,min(20,r["gain"]))
    angle=max(viable,key=quality);heading=key if key in UNIT else None if key=="x" else held_key(s)
    if heading==angle:return
    route=outlets[angle];label=KEY_TO_ACTION.get(key,key).replace("_"," ")
    opts=[f"{key}={label}, planned button" + (f", projected space {space[heading]:.1f} m" if heading in space else ""),
          f"{angle}=turn {KEY_TO_ACTION[angle].replace('_',' ')}, projected room {space[angle]:.1f} m, then facing "
          f"#{route['shirt']} with lane {route['lane']:.1f} m and receiver space {route['room']:.1f} m"]
    if (n+s["steps_left"])%2:opts.reverse()
    text=(f"@ #{n} first controls the ball in our half. Nearest rival {x[2]:.1f} m. "
          f"Similar short pass requests released before the rival's touch about {round(chance*10)*10}% of the time. "
          +" | ".join(opts))
    return text,dict(original=key,alternative=angle,options=[key,angle],target=route["shirt"])


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],OUT,SYSTEM,offer,model_path=FORECAST/"heads.json",observe_possession=True)
    else:
        archive=sources()
        compare(OUT,SYSTEM,METHOD,__file__,{"development":archive["tune"][:35],"confirmation":archive["held"][40:]})
