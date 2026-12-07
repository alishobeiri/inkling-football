"""Give Inkling a choice of first defender before an unchallenged carrier reaches shooting range."""
from math import dist

from defensive_switch import SWITCH_RULES
from outlet_pass_intent import pair
from phase_controls import keys_for
from pressure_controls import PRESSURE_RULES
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import M,metres


GUIDE=("You defend the left goal. Their carrier is running toward shooting range with time on the ball. "
       "Choose who closes him. If @ is the cover behind another defender, a teammate press can leave @ free "
       "to screen the next ball. If @ has the shorter approach, @ can press. Consider which passing lane "
       "would open and where the keeper is. Pressure can be released at the next review. "
       +PRESSURE_RULES+" "+SWITCH_RULES+BALANCED_SUFFIX)
REVIEW=("You defend the left goal. Review the press you started on a central run. Keep it if the challenge "
        "is still useful, or release it if the runner has passed, the ball has changed hands or your cover "
        "is being pulled away. "+PRESSURE_RULES+" "+SWITCH_RULES+BALANCED_SUFFIX)
HOLD={"c":("pressure","C"),"b":("team_pressure","B")}
NAMES=keys_for(True,True,True)


def opening(memory,t,before,s,usual):
    n=s["active"]
    side,carrier=s["possession"]
    if (not n or side!=1 or not carrier or s["mode"]!="normal" or s["score"][1] or
        before["mode"]!="normal" or before["possession"]!=s["possession"] or before["score"]!=s["score"] or
        t<memory.get("next",0) or s["ball"][2]>1.5 or usual in ("c","b","C","B","g","G") or
        "pressure" in s["sticky"] or "team_pressure" in s["sticky"]):
        return
    runner=metres(s["theirs"][carrier])
    vx,vy=metres(s["theirs_direction"][carrier])
    depth=runner[0]+M
    if not (13<depth<=35 and abs(runner[1])<20 and vx<-.12 and depth+12*vx<=22 and abs(runner[1]+12*vy)<19):
        return
    rivals=sorted((dist(metres(p),runner),j) for j,p in enumerate(s["ours"]) if j and s["ours_active"][j])
    if len(rivals)<2 or not 4<rivals[0][0]<=15:
        return
    gap=dist(metres(s["ours"][n]),runner)
    other_gap,other=next(v for v in rivals if v[1]!=n)
    future=projected(s,"theirs",carrier,6)
    def relation(j):
        p=metres(s["ours"][j])
        return "goal-side" if p[0]<runner[0] else "upfield of the carrier"
    support=[(dist(metres(s["theirs"][j]),(-M,0)),j) for j,on in enumerate(s["theirs_active"])
             if j and j!=carrier and on and abs(metres(s["theirs"][j])[1])<19]
    outlet=""
    if support:
        _,shirt=min(support)
        receiver=metres(s["theirs"][shirt])
        markers=sorted((dist(metres(s["ours"][j]),receiver),j) for _,j in rivals)
        outlet=(f' Their central outlet #{shirt} is {M+receiver[0]:.1f} m from our goal line. '
                f'Our closest marker to him is #{markers[0][1]} at {markers[0][0]:.1f} m.')
    memory["next"]=t+50
    choices=[f'{usual}=continue {NAMES[usual].replace("_"," ")}', 'c=send @ to press the carrier',
             'b=call another defender to press and keep control of @']
    text=(f'Their #{carrier} has the ball {depth:.1f} m from our goal line, {abs(runner[1]):.1f} m from '
          f'centre and closing at {-10*vx:.1f} m/s. Our nearest outfielder is still {rivals[0][0]:.1f} m away. '
          f'@ #{n} is {relation(n)}, {gap:.1f} m from the carrier now, '
          f'{dist(projected(s,"ours",n,6),future):.1f} m in 0.6 s. Other closest defender #{other} is '
          f'{relation(other)}, {other_gap:.1f} m away, {dist(projected(s,"ours",other,6),future):.1f} m '
          f'in 0.6 s. Keeper {M+metres(s["ours"][0])[0]:.1f} m off our line.'+outlet+" "+" | ".join(choices))
    return dict(menu=text,active=n,carrier=carrier,other=other,depth=depth,nearest_gap=rivals[0][0])


def reconsider(game,t,usual,choose):
    original=speed(game,t,usual,choose)
    if not t:
        return original
    rows=game["decisions"]
    s=rows[t]["state"]
    held=game.get("central_run_press")
    if held:
        sticky,release=HOLD[held["button"]]
        if sticky not in s["sticky"]:
            del game["central_run_press"]
        elif (t>=held["review"] or s["possession"]!=held["possession"] or s["active"]!=held["active"]
              or s["mode"]!=held["mode"] or s["score"]!=rows[t-1]["state"]["score"]):
            who="@" if held["button"]=="c" else "another defender"
            owner,shirt=s["possession"]
            possession="loose ball" if owner<0 else ("our" if owner==0 else "their")+f" #{shirt} has it"
            text=(f'After {(t-held["start"])/10:.1f} s of pressing with {who}, {possession}. '
                  f'Play is {s["mode"]}. @ #{s["active"]} is {dist(metres(s["ours"][s["active"]]),metres(s["ball"])):.1f} m '
                  f'from the ball. {release}=release this press | {original}=continue {NAMES[original].replace("_"," ")} with the press held')
            picked=choose(pair(REVIEW,text))
            if picked not in (original,release):
                raise ValueError("Unlisted pressure review")
            if picked==release:
                del game["central_run_press"]
            else:
                held.update(review=t+4,active=s["active"],possession=s["possession"],mode=s["mode"])
            game.setdefault("unopposed_run_choices",[]).append(dict(stage="review",tick=t,original=original,key=picked))
            return picked
        else:
            return original
    cue=opening(game.setdefault("central_run_memory",{}),t,rows[t-1]["state"],s,original)
    if not cue:
        return original
    picked=choose(pair(GUIDE,cue["menu"]))
    if picked not in (original,"b","c"):
        raise ValueError("Unlisted first defender")
    if picked in HOLD:
        game["central_run_press"]=dict(button=picked,start=t,review=t+4,possession=s["possession"],mode=s["mode"],active=cue["active"])
    game.setdefault("unopposed_run_choices",[]).append(dict(stage="first",tick=t,original=original,key=picked,
        active=cue["active"],other=cue["other"],carrier=cue["carrier"]))
    return picked
