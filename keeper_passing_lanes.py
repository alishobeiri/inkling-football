"""Compare the routes the ball and the closest intercepting opponent can take."""
from math import dist
from offside_attempt import initial_request
from passing_targets import held_key
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT,projected,ranked_receivers
from shot_preparation import metres

SYSTEM=("You control @, the goalkeeper. We defend the left goal. Check whether an opponent can get to "
        "the path of the pass before it reaches a teammate. An opponent can shoot first time. "
        "Choose one displayed button."+MENU_SUFFIX)
LABEL={"9":"up and right","6":"straight upfield","3":"down and right"}
CARDS_SYSTEM=("You are @, our goalkeeper. Pick a distribution. Protect the goal against a first-time shot "
              "and look for a teammate who can control the next ball. The direction key turns your body. "
              "You can pass on the following step. Choose one displayed button."+MENU_SUFFIX)


def lane(s,aim):
    origin=metres(s["ball"]);u,v=UNIT[aim]
    possibilities=[]
    for j,on in enumerate(s["theirs_active"]):
        if not on:continue
        for along in (3,5,7,9,11,13,15,18):
            point=(origin[0]+along*u,origin[1]+along*v)
            # Allow time to kick, then time for a ground ball to reach this point.
            t=min(10,5+along/1.6)
            gap=dist(point,projected(s,"theirs",j,t))
            if abs(point[1])<=34:possibilities.append((gap,j,along))
    clearance=min(possibilities)[0]
    close=[p for p in possibilities if p[0]<=2.5]
    gap,shirt,along=min(close,key=lambda p:(p[2],p[0])) if close else min(possibilities)
    return dict(aim=aim,gap=round(clearance,1),threat_gap=round(gap,1),shirt=shirt,along=along)


def offer(rows,i,key):
    s=rows[i]["state"];head=held_key(s)
    if (key not in ("p","l") or s["active"]!=0 or s["possession"]!=[0,0] or
            s["mode"]!="normal" or s["ball"][0]>-.6 or head not in LABEL or not initial_request(rows,i)):return
    regular=lane(s,head)
    if regular["gap"]>3:return
    routes=[lane(s,a) for a in ("9","3") if a!=head]
    best=max(routes,key=lambda r:r["gap"])
    if best["gap"]<regular["gap"]+1.5:return
    keyname="short pass" if key=="p" else "long ground pass"
    text=(f"@ is the keeper. A ground pass {LABEL[head]} brings the ball within an estimated "
          f"{regular['threat_gap']:.0f} m of opponent #{regular['shirt']}, {regular['along']} m into its path. "
          f"The {LABEL[best['aim']]} route has about {best['gap']:.0f} m of clearance over the first 18 m. "
          f"{best['aim']}=turn toward the clearer side | {key}=play the {keyname} on the current heading | h=lob upfield now")
    return dict(key=key,aim=best["aim"],text=text,regular=regular,other=best)


def receiver_card(state, direction):
    """Forecast an assisted ground pass using the current observation alone."""
    origin = metres(state["ball"])
    estimates = ranked_receivers(state, direction, 6, 10)
    shirt = estimates[0][1]
    destination = projected(state, "ours", shirt, 7)
    length = dist(origin, destination)
    opponents = [n for n, playing in enumerate(state["theirs_active"]) if playing]
    samples = []
    for step in range(1, 11):
        fraction = step / 10
        point = tuple(a + fraction * (b-a) for a, b in zip(origin, destination))
        ticks = min(10, 5 + fraction * length / 1.6)
        samples.extend((dist(point, projected(state, "theirs", n, ticks)), n, fraction * length)
                       for n in opponents)
    gap, marker, along = min(samples)
    # Assisted direction can differ from the stick angle. Check both routes.
    ray = lane(state, direction)
    if ray["along"] <= length + 2 and ray["threat_gap"] < gap:
        gap, marker, along = ray["threat_gap"], ray["shirt"], ray["along"]
    return dict(shirt=shirt, clearance=round(gap, 1), blocker=marker, along=round(along, 1),
                room=round(min(dist(destination, projected(state, "theirs", n, 10)) for n in opponents), 1))


def cards(rows, i, key):
    event = offer(rows, i, key)
    if not event:
        return None
    state = rows[i]["state"]
    heading = event["regular"]["aim"]
    center = receiver_card(state, heading)
    wide = receiver_card(state, event["aim"])
    if center["shirt"] == wide["shirt"] or wide["clearance"] < center["clearance"] + 1.5:
        return None
    aim = event["aim"]
    label = "long ground pass" if key == "l" else "short ground pass"
    event.update(center=center, wide=wide, text=(
        f"@ keeper near our goal. Opponent #{center['blocker']} can cut out the ground pass toward "
        f"#{center['shirt']} about {center['along']:.0f} m ahead and shoot on their first touch. "
        f"{aim}=turn {LABEL[aim]} for a ground pass toward #{wide['shirt']}, "
        f"estimated lane clearance {wide['clearance']:.0f} m and receiving space {wide['room']:.0f} m"
        f" | {key}={label} toward #{center['shirt']}, opponent #{center['blocker']} is in the lane"
        f" | h=loft over the first opponent on the current heading"))
    return event


def next_button(rows,start,i,key,e,ask):
    aim=e["aim"];s=rows[i]["state"]
    if i-start>12 or rows[start]["reply"]!=aim or s["mode"]!="normal" or s["possession"]!=[0,0] or s["active"]!=0:return key
    if s["score"]!=rows[start]["state"]["score"] or any(r["state"]["possession"]!=[0,0] for r in rows[start:i]):return key
    if i==start+1:
        f=lane(s,aim);choices={"p":"short ground pass on this heading","h":"loft the ball up this side"}
        if key not in choices:
            from phase_controls import keys_for
            choices[key]=keys_for(True,True,True)[key].replace("_"," ")
        return ask(SYSTEM,f"You turned {LABEL[aim]}. Projected ground clearance {f['gap']:.0f} m. "
                   +" | ".join(f"{a}={t}" for a,t in choices.items()))
    if rows[start+1]["reply"] not in ("p","l","h") or any(r["reply"]!=aim for r in rows[start+2:i]) or key==aim:return key
    from phase_controls import keys_for
    return ask(SYSTEM,f"You requested a pass up the clearer side. {aim}=keep that direction through contact | "
               f"{key}={keys_for(True,True,True)[key].replace('_',' ')}")
