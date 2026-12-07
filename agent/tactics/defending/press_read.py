"""Describe which outfielder can meet the carrier and where @ can recover after releasing pressure."""
from math import hypot

from tactical_context import direction, xy


def opponent(s):
    return s["mode"] == "normal" and s["possession"][0] == 1 and s["active"] != 0


def geometry(s):
    n = s["active"]
    bx, by = xy(s["ball"])
    mx, my = xy(s["ours"][n])
    vx, vy = xy(s["theirs_direction"][s["possession"][1]])
    tx, ty = max(-.98,min(.98,bx+5*vx)), max(-.62,min(.62,by+5*vy))
    defenders = [xy(p) for i,p in enumerate(s["ours"]) if i not in (0,n) and s["ours_active"][i]]
    deep = [(x,y) for x,y in defenders if x <= tx]
    my_gap = hypot(mx-tx, my-ty)
    helper_gap = min((hypot(x-tx,y-ty) for x,y in deep), default=2)
    cover = direction((max(-.97, tx-.09), .77*ty), (mx,my))
    return dict(ball_x=bx, width=abs(by), gap=my_gap, behind=mx-tx, helper=helper_gap,
                helper_advantage=my_gap-helper_gap, goalward=-vx, cover=cover,
                chase=direction((bx,by),(mx,my)))


def eligible(s):
    return opponent(s) and "pressure" in s["sticky"] and s["ball"][0] <= .5


def handoff(g):
    return g["helper"] < .12 and g["helper_advantage"] > .012 and g["behind"] > 0


def applies(s, cfg):
    return eligible(s) and (cfg.get("scope") != "handoff" or handoff(geometry(s)))


def messages(game, index):
    from player_context import messages_at
    rows = game["decisions"]
    s = rows[index]["state"]
    features = game["features"].copy()
    cfg = features.pop("press_read")
    base = messages_at(dict(game,features=features),index)
    if not opponent(s):
        return base
    if applies(s,cfg):
        g = geometry(s)
        if cfg.get("rule"):
            rule = cfg["rule"]
            below = g[rule["field"]] <= rule["threshold"]
            if below != rule["below"]:
                return base
            advice = rule["advice"]
        elif handoff(g):
            advice = "A second defender is goal-side and close to the runner. @ can recover inside."
        else:
            advice = ("@ has the shorter route to the next touch." if g["helper_advantage"] < 0
                      else "A goal-side teammate is nearer the runner's next touch.")
        bearing = g["chase"]
        text = (f"{advice} {bearing}=keep personal pressure and follow the carrier | "
                "C=release personal pressure so @ can cover the route to goal")
        return [base[0], {"role":"user","content":text}]
    if cfg.get("recover_ticks") and "pressure" not in s["sticky"]:
        for row in reversed(rows[max(0,index-6):index]):
            prev = row["state"]
            if (s["active"] != prev["active"] or s["possession"] != prev["possession"] or
                    prev["mode"] != "normal" or prev["steps_left"]-s["steps_left"] > cfg["recover_ticks"]):
                break
            if row.get("reply") != "C" or not applies(prev,cfg):
                continue
            if cfg.get("rule"):
                rule = cfg["rule"]
                if (geometry(prev)[rule["field"]] <= rule["threshold"]) != rule["below"]:
                    break
            g = geometry(s)
            text = (f"Personal pressure is off. {g['cover']}=recover inside the runner to cover goal | "
                    "c=engage personal pressure again")
            from pressure_controls import PRESSURE_RULES
            return [{"role":"system","content":game["system_prompt"]+"\n"+PRESSURE_RULES},
                    {"role":"user","content":text}]
    return base
