"""Add the opponent's observed scoring threat and nearby cover to Inkling's existing choices."""
from math import dist

from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX, displayed_keys
from tactical_context import xy

METRES = 54.4


def note(rows,i,shirt,detail):
    s=rows[i]["state"]
    side,carrier=s["possession"]
    n=s["active"]
    if s["mode"]!="normal" or side!=1 or not n or not s["theirs_active"][shirt]:
        return None
    bx,by=xy(s["ball"])
    rx,ry=xy(s["theirs"][shirt])
    if (1+rx)*METRES>42 or abs(ry)*METRES>23 or bx>.16:
        return None
    me=xy(s["ours"][n])
    distance=dist(me,(rx,ry))*METRES
    if distance>17:
        return None
    on_ball=carrier==shirt
    if not on_ball and (dist((bx,by),(rx,ry))*METRES>38 or rx>bx+.08):
        return None
    role="has the ball" if on_ball else "is an option for the next pass"
    prefix=f"Their #{shirt} {role}. He was their most frequent last attacker before goals in earlier medium matches."
    if detail=="profile":
        return prefix
    others=[xy(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j not in (0,n) and on]
    between=any(px<rx and abs(py-ry)<.09 and (rx-px)*METRES<12 for px,py in others)
    position=("@ is goal-side" if me[0]<rx-.012 else "@ is chasing" if me[0]>rx+.015 else "@ is level")
    distance="within tackling distance" if distance<2 else "a few steps away" if distance<6 else "several metres away"
    help_text="A teammate covers behind him." if between else "No nearby teammate covers his route to goal."
    if not on_ball and others and min(dist((bx,by),p) for p in others)<dist(me,(bx,by))-.02:
        help_text+=" A teammate is closer to the passer."
    return f"{prefix} {position}, {distance}. {help_text}"


def briefing(game,i):
    from phase_controls import keys_for,options
    from player_context import messages_at
    fs=game["features"].copy()
    cfg=fs.pop("opponent_scout")
    text=note(game["decisions"],i,cfg["shirt"],cfg["detail"])
    if text is None:
        return None
    ordinary=messages_at(dict(game,features=fs),i)
    controls=keys_for(*options(fs))
    keys=displayed_keys(ordinary[1]["content"],controls)
    if len(keys)<2:
        return None
    prompt=ordinary[1]["content"] if cfg["detail"]=="menu_only" else text+" "+ordinary[1]["content"]
    assert displayed_keys(prompt,controls)==keys
    system=ordinary[0]["content"]
    if not system.endswith((MENU_SUFFIX,BALANCED_SUFFIX)):
        system+=MENU_SUFFIX
    return [dict(role="system",content=system),dict(role="user",content=prompt)],keys,dict(on_ball=game["decisions"][i]["state"]["possession"][1]==cfg["shirt"])


def messages(game,i):
    cue=briefing(game,i)
    return cue[0] if cue else None
