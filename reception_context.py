"""Offer a first-time pass or clearance while a defender approaches a contested low ball."""
from demonstration_context import measurements
from demonstration_scout import scores, weights
from ground_reception import situation
from player_context import ACTION_KEYS, KEY_TO_ACTION

KICKS={"p","l","s"}


def messages(game,index):
    if index<1:
        return None
    rows=game["decisions"]
    s=rows[index]["state"];prior=rows[index-1]["state"]
    n=s["active"];side,owner=s["possession"]
    if not n or s["mode"]!="normal" or s["ball"][0]>-.33 or side==1:
        return None
    def cue_at(i):
        return situation(rows[i]["state"],rows[i-1]["state"]) if i>=1 else None
    def already_offered(i):
        # Offer a kick once per continuous approach, then give its directional follow-up once.
        return (i>1 and rows[i-1]["state"]["active"]==rows[i]["state"]["active"] and cue_at(i-1) is not None)
    prev_key=rows[index-1].get("reply")
    previous=cue_at(index-1) if prev_key in KICKS and prior["active"]==n and prior["score"]==s["score"] else None
    follow=previous is not None and not already_offered(index-1) and (side==-1 or owner==n)
    cue=previous if follow else cue_at(index)
    if cue is None or (not follow and already_offered(index)):
        return None
    scout=game["features"]["demonstration_scout"]
    ranked=scores(measurements(s,rows[max(0,index-4):index]),weights(scout["path"],scout["sha256"]))
    customary=ACTION_KEYS[int(ranked.argmax())]
    options={customary:KEY_TO_ACTION[customary].replace("_"," ")}
    f=cue["facts"]
    if follow:
        target=cue["short_aim"] if prev_key=="p" else "6" if prev_key=="l" else cue["wide"]
        options[target]="aim toward the short outlet" if prev_key=="p" and cue["receiver"] is not None else "aim the clearance upfield"
        if len(options)==1:
            return None
        text=f"@ just pressed {KEY_TO_ACTION[prev_key].replace('_',' ')} as the loose ball arrived. The kick can still take a direction. "
    else:
        options["s"]="queue a first-time clearance with the shot button"
        options["l"]="queue a long ground pass upfield"
        if cue["receiver"] is not None and f["outlet_lane"]>2.5:
            options["p"]="queue a short pass toward the open outlet"
        if customary in KICKS:
            wait=next((k for k in (ACTION_KEYS[int(i)] for i in ranked.argsort()[::-1])
                       if k in "632147895"),"5")
            options[wait]="continue meeting the ball and decide on contact"
        ours="under 3 m" if f["gap"]<3 else "3 to 7 m"
        race="the opponent is closer" if f["marker_gap"]<f["gap"]-1 else "we are closer" if f["marker_gap"]>f["gap"]+1 else "both players are close"
        text=f"Contested low ball approaching @ in our defensive third, {ours} away. {race.capitalize()}. "
    text+=" | ".join(f"{k}={options[k]}" for k in ACTION_KEYS if k in options)
    return [dict(role="system",content=game["features"]["ground_reception"]["system"]),dict(role="user",content=text)]
