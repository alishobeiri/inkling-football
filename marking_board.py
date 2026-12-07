"""Show the four players involved in a marking assignment at the start of an opposing attack."""
from math import dist

from concession_risk import messages as ranked_messages
from marking_assignments import assignments, METRES
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import direction, xy

GUIDE=("You control @. Our goal is to the left. Read the distances before deciding whether to stay on "
       "your current route, take away their pass, or cover the runner goal-side. Another defender can "
       "pressure their carrier. Reply with one displayed button.")


def distances(s,r):
    x,y=xy(s["ball"])
    mx,my=xy(s["ours"][s["active"]])
    rx,ry=xy(s["theirs"][r["runner"]])
    return dict(ball_depth=(x+1)*METRES,ball_width=abs(y)*METRES,help_gap=r["help_gap"],
                my_gap=r["my_gap"],mark_gap=r["mark_gap"],goal_side=(x-mx)*METRES,
                pass_length=dist((x,y),(rx,ry))*METRES,runner_width=abs(ry)*METRES,
                lane_gap=dist((mx,my),r["lane"])*METRES)


def fits(facts,rule):
    value=facts[rule["field"]]
    return value<rule["threshold"] if rule["below"] else value>=rule["threshold"]


def opening(rows,i):
    roles=assignments(rows[i]["state"])
    if roles and not any(assignments(rows[j]["state"]) for j in range(max(0,i-32),i)):
        return roles
    return None


def field(s,roles):
    return {"@":xy(s["ours"][s["active"]]),"P":xy(s["ours"][roles["presser"]]),
            "B":xy(s["theirs"][roles["carrier"]]),"R":xy(s["theirs"][roles["runner"]])}


def inset(players):
    # Print every symbol, including when players share a cell. The inset contains only these four players.
    xs=[x*METRES for x,y in players.values()]
    ys=[y*METRES for x,y in players.values()]
    cell=max(3.,(max(xs)-min(xs))/8,(max(ys)-min(ys))/5)
    cells={}
    for char,(x,y) in players.items():
        column=round((x*METRES-min(xs))/cell)
        row=round((y*METRES-min(ys))/cell)
        cells.setdefault((row,column),[]).append(char)
    w=1+max(col for row,col in cells)
    h=1+max(row for row,col in cells)
    width=max(len(symbols) for symbols in cells.values())
    lines=[" ".join(("".join(cells.get((row,col),())) or ".").ljust(width) for col in range(w)).rstrip() for row in range(h)]
    return "\n".join(lines)


def briefing(game,i,roles=None):
    rows=game["decisions"]
    s=rows[i]["state"]
    if roles is None:
        roles=opening(rows,i)
    if roles is None:
        return None
    players=field(s,roles)
    cfg=game["features"]["marking_board"]
    rule=cfg.get("rule")
    if rule and not fits(distances(s,roles),rule):
        return None
    base=ranked_messages(game,i)[1]["content"].split("preference is ")[1][0]
    labels={base:[KEY_TO_ACTION[base].replace("_"," ")+" (usual)"]}
    for option,note in (("lane","cut the pass"),("mark","guard the goal side of the runner")):
        if rule and rule["mode"]!=option:
            continue
        t=roles[option]
        k=direction(t,roles["head"]) if dist(players["@"],t)*METRES>1.2 else ("x" if held_key(s) else "5")
        labels.setdefault(k,[]).append(note)
    if len(labels)<2:
        return None
    def even(m):
        return int(2*round(m/2))
    gx,gy=players["R"]
    runner="central" if abs(gy)*METRES<12 else "wide"
    depth=even((1+gx)*METRES)
    facts=(f"Distances rounded to 2 m. Our teammate P is {even(roles['help_gap'])} m from their carrier B. @ is {even(roles['my_gap'])} m from B. "
           f"Their {runner} runner R is {depth} m from our goal line. @ is {even(dist(players['@'],players['R'])*METRES)} m from R.")
    if cfg["view"]=="map":
        facts+="\nFour-player inset. @ you, P teammate, B carrier, R runner. Our goal is left.\n"+inset(players)
    if rule:
        chosen=next(k for k in labels if k!=base)
        facts+=(f" In {rule['examples']} similar replayed openings, {chosen} conceded {rule['new_ga']} and "
                f"scored {rule['new_gf']} over the next 14 seconds. Usual conceded {rule['base_ga']} and "
                f"scored {rule['base_gf']}.")
    keys=tuple(k for k in ACTION_KEYS if k in labels)
    return facts+"\n"+" | ".join(f"{k}="+", ".join(labels[k]) for k in keys),keys


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["marking_board"]["system"]),
                dict(role="user",content=cue[0])]
