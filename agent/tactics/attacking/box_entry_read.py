"""Let Inkling compare its movement with a learned defensive option when a carrier enters our box."""
from math import dist
from pathlib import Path

from action_availability import inactive_buttons
from delivery_approach import displacement
from hard_demonstration_read import logits
from keeper_support import open_square_pass
from match_store import digest
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import M, metres


SYSTEM = ("You control @. Their ball carrier is entering our penalty area. Our goal is at depth 0, width 0. "
          "Depth increases upfield and positive width points toward the bottom touchline on the minimap. "
          "Choose one input for this tick. Close a reachable shooting lane while keeping cover for a square pass. "
          "A direction and sprint stay held until changed." + MENU_SUFFIX)


def runtime():
    names = ("box_entry_read","hard_demonstration_read","action_availability","delivery_approach","keeper_support",
             "mirrored_scout","spatial_scout","demonstration_scout","short_pass_projection","shot_preparation")
    return {name:digest(Path(__file__).with_name(name+".py").read_text()) for name in names}


def in_box(point):
    return point[0] <= -M + 16.5 and abs(point[1]) <= 20.16


def opening(memory, tick, s):
    side, shirt = s["possession"]
    if s["score"][1] or s["mode"] != "normal" or side == 0 or memory.get("score") != s["score"]:
        memory.pop("last_carrier",None)
        memory.pop("entered",None)
        memory["score"] = s["score"]
    if s["score"][1] or s["mode"] != "normal" or side != 1:
        return False
    ball = metres(s["ball"])
    inside = in_box(ball)
    previous = memory.get("last_carrier")
    memory["last_carrier"] = (shirt,tick)
    entered = memory.get("entered",False)
    if inside:
        memory["entered"] = True
    if (entered or not shirt or not s["active"] or previous is None or previous[0] != shirt or
            tick-previous[1] > 10 or tick < memory.get("next_alert",0) or s["ball"][2] > 1.5):
        return False
    dx,dy = metres(s["theirs_direction"][shirt])
    if not inside and not in_box((ball[0]+6*dx,ball[1]+6*dy)):
        return False
    memory.update(entered=True,next_alert=tick+50)
    return True


def proposed(rows, index, original, features):
    model = features["box_entry_read"]
    scores = logits(rows,index,features["demonstration_scout"],model["spatial"],model)
    unavailable = inactive_buttons(rows[index]["state"]) | {"p","h","l","s","d"}
    return max((k for k in ACTION_KEYS if k == original or k not in unavailable),
               key=lambda k:scores[ACTION_KEYS.index(k)])


def observation(s, keys, movement_model):
    n, carrier = s["active"],s["possession"][1]
    def position(p):
        return f"({p[0]+M:.1f}, {p[1]:+.1f})"
    def run(team, shirt):
        return position(projected(s,team,shirt,0))+" to "+position(projected(s,team,shirt,3))
    touch = projected(s,"theirs",carrier,3)
    distance = max(.01,dist(touch,(-M,0)))
    portion = min(1.,2.5/distance)
    block = (touch[0]+portion*(-M-touch[0]), touch[1]*(1-portion))
    helpers = [j for j,on in enumerate(s["ours_active"]) if on and j not in (0,n)]
    helper = min(helpers,key=lambda j:dist(touch,projected(s,"ours",j,3)),default=None)
    support = f" Covering teammate #{helper} {run('ours',helper)}." if helper is not None else ""
    aim = held_key(s)
    held = KEY_TO_ACTION[aim].replace("_"," ") if aim else "none"
    text = (f"Positions in metres now and in 0.3 s at current speed. Their #{carrier} {run('theirs',carrier)}. "
            f"@ #{n} {run('ours',n)}.{support} Our keeper {position(projected(s,'ours',0,0))}. "
            f"Shooting lane 2.5 m goal-side of their projected touch {position(block)}. "
            f"{'An open square pass' if open_square_pass(s) else 'No clear square pass'} is visible. "
            f"Direction held {held}, sprint {'on' if 'sprint' in s['sticky'] else 'off'}. ")
    start = metres(s["ours"][n])
    options = []
    for k in sorted(keys):
        label = "continue held controls" if k=="5" else KEY_TO_ACTION[k].replace("_"," ")
        delta = displacement(s,k,3,movement_model)
        if delta is not None:
            end = (start[0]+delta[0],start[1]+delta[1])
            label += f", holding for 0.3 s leaves {dist(end,touch):.1f} m to carrier and {dist(end,block):.1f} m to shooting lane"
        options.append(f"{k}={label}")
    return text + " | ".join(options)


def reconsider(game, index, original, choose):
    rows,features = game["decisions"],game["features"]
    s = rows[index]["state"]
    if not opening(game.setdefault("box_entry_read_memory",{}),index,s) or original not in ACTION_KEYS:
        return original
    alternative = proposed(rows,index,original,features)
    if alternative == original:
        return original
    text = observation(s,(original,alternative),features["defend_wide_delivery"]["approach_model"])
    selected = choose(pair(SYSTEM,text))
    if selected not in (original,alternative):
        raise ValueError("Inkling returned a control outside the defensive comparison")
    rows[index]["box_entry_read"] = dict(original=original,alternative=alternative,observation=text)
    return selected


def messages(game, index):
    return pair(SYSTEM,game["decisions"][index]["box_entry_read"]["observation"])
