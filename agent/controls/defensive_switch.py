"""Register the native switch button and describe defensive handovers using visible positions."""
from functools import lru_cache
from math import hypot

import pressure_controls
from tactical_context import direction, xy

SWITCH_RULES = ("On defense w asks the game to switch @ to another outfield teammate. "
                "The game selects the teammate. Read who you control after a switch.")


def keys_for(pressure, switch=False):
    keys = pressure_controls.keys_for(pressure)
    return {**keys, "w":"switch"} if switch else keys


def prompt_keys(system):
    return keys_for(pressure_controls.PRESSURE_RULES in system, SWITCH_RULES in system)


@lru_cache(maxsize=4)
def native_controls(pressure, switch=False):
    base, indices, sticky = pressure_controls.native_controls(pressure)
    if not switch:
        return base, indices, sticky
    from gfootball.env import football_action_set as native
    name = base+"_switch"
    actions = [*native.get_action_set({"action_set":base}),native.action_switch]
    native.action_set_dict[name] = actions
    assert not native.action_switch._sticky
    return name, {str(a):i for i,a in enumerate(actions)}, sticky


def messages(game, index):
    from player_context import messages_at
    features = game["features"].copy()
    cfg = features.pop("defensive_switch")
    base = messages_at(dict(game,features=features),index)
    rows = game["decisions"]
    s = rows[index]["state"]
    active = s["active"]
    if index and rows[index-1].get("reply") == "w":
        old = rows[index-1]["state"]["active"]
        change = (f"Control moved from #{old} to @{active}." if old!=active
                  else f"The switch request left @{active} in control.")
        return [base[0],{"role":"user","content":change+" "+base[-1]["content"]}]
    side,owner=s["possession"]
    if s["mode"]!="normal" or side!=1 or active==0:
        return base
    cooldown=cfg.get("cooldown",12)
    for prior in reversed(rows[max(0,index-cooldown):index]):
        if prior["state"]["steps_left"]-s["steps_left"]>=cooldown:
            break
        if prior.get("reply")=="w":
            return base
    ball=xy(s["ball"])
    me=xy(s["ours"][active])
    velocity=xy(s["theirs_direction"][owner])
    if ball[0]>cfg.get("start_x",.10) or me[0]<ball[0]+cfg.get("behind",.025):
        return base
    target=(max(-.97,ball[0]+8*velocity[0]-.04),.85*(ball[1]+8*velocity[1]))
    distance=hypot(me[0]-target[0],me[1]-target[1])
    other=[(hypot(x-target[0],y-target[1]),i) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
           if on and i not in (active,0) for x,y in [xy(p)] if x<ball[0]+.012]
    if not other:
        return base
    gap, candidate=min(other)
    if gap+cfg.get("advantage",.025)>=distance:
        return base
    steer=direction(target,me)
    text=(f"@ is chasing from behind. A teammate is goal-side and nearer the carrier's projected route. "
          f"w=request a switch to another defender | {steer}=recover inside with @")
    # The candidate is a visible teammate, not a guaranteed native switch target.
    if cfg.get("identity"):
        text=f"Controlled @{active}. Covering teammate #{candidate}. "+text
    system=game["system_prompt"]
    if "pressure" in features:
        system+="\n"+pressure_controls.PRESSURE_RULES
    system+="\n"+SWITCH_RULES
    return [{"role":"system","content":system},{"role":"user","content":text}]
