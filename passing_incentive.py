"""Expose a safe progressive pass or quick return alongside the option to carry."""
from math import hypot
from passing_reward import PASS_ACTIONS
from passing_targets import held_key, receiver_on_heading, receivers
from tactical_context import KEYS, direction, lane_gap, xy

PASS_INSTRUCTION = ("Win and protect our goal. In open play, a completed pass to a new receiver in this "
                    "possession earns a passing point. A progressive pass or advancing one-two earns extra. "
                    "When safe, choose the pass before carrying. Take a clear shot when available.")


def instruction(setting):
    return setting.get("instruction", PASS_INSTRUCTION) if isinstance(setting, dict) else PASS_INSTRUCTION


def report(game, index):
    rows = game["decisions"]
    row = rows[index]
    s = row["state"]
    settings = game["features"]["passing_incentive"]
    settings = settings if isinstance(settings, dict) else {}
    n = s["active"]
    if (s["mode"] != "normal" or n == 0 or s["possession"] != [0,n]
            or "pressure" in s["sticky"] or "team_pressure" in s["sticky"]):
        return None
    x,y = xy(s["ours"][n])
    if x < settings.get("from_x", -.6) or x > settings.get("to_x", 1.1) or x > .70 and abs(y)<.23:
        return None
    previous = rows[index-1]["state"] if index else None
    _,_,targets = receivers(s,previous)
    opponents = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    if not targets or not opponents:
        return None
    held = held_key(s)
    line = sorted((p[0] for p in opponents),reverse=True)
    onside = max(0,s["ball"][0],line[1] if len(line)>1 else 1)
    near = min(hypot(ox-x,oy-y) for ox,oy in opponents)
    previous_passer = None
    for prior in reversed(rows[max(0,index-16):index]):
        st = prior["state"]
        if st["mode"] != "normal" or st["possession"][0] == 1 or st["score"] != s["score"]:
            break
        if st["possession"][0] == 0 and st["possession"][1] != n:
            if prior.get("action") in PASS_ACTIONS:
                previous_passer = st["possession"][1], st["ball"][0]
                break
    choices = []
    for key in KEYS:
        i,rx,ry = receiver_on_heading(x,y,targets,key,.16)
        dx,dy=rx-x,ry-y
        length=hypot(dx,dy)
        if i==0 or not .085<length<.49 or s["ours"][i][0]>onside+.002:
            continue
        returned = previous_passer and i==previous_passer[0] and rx-previous_passer[1]>.055
        if settings.get("return_only") and not returned:
            continue
        if dx<.085 and not returned:
            continue
        if settings.get("selective") and not returned and (key!=held or near>.115 or length>.36):
            continue
        room=min(hypot(ox-rx,oy-ry) for ox,oy in opponents)
        if room < settings.get("receiver_room", .080) or key!=held and near<.075:
            continue
        lane=lane_gap((x,y),(rx,ry),opponents)
        if lane < settings.get("lane", .033)+.05*length:
            continue
        quality = dx + min(.15,lane) + .65*min(.18,room) - .18*length + (.15 if key==held else 0)
        choices.append((quality+(.12 if returned else 0), key, bool(returned)))
    if not choices:
        return None
    _,key,returned = max(choices)
    target = "return pass to the advancing teammate" if returned else "forward pass to the open teammate"
    carry = direction((.95, .4*y),(x,y))
    if settings.get("instruction"):
        clear = lane_gap((x,y),(min(.99,x+.14),y*.94),opponents) > .065 and near > .08
        lane_state = "open" if clear else "closing under pressure"
        if key == held:
            return f"Current running lane is {lane_state}. p=pass now, {target} | {carry}=carry toward goal"
        return f"Current running lane is {lane_state}. {key}=face the receiver for a {target} | 5=continue the held run"
    if key == held:
        return f"@ already faces a clear passing lane. p=play the {target} now | {carry}=carry toward goal"
    return f"A safe {target} is available after turning. {key}=face the receiver | 5=continue the current run"
