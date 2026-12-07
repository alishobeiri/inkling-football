"""Describe sprint and the nearest challenge as a defender takes a touch in our half."""
from math import dist

from passing_targets import held_key
from player_context import KEY_TO_ACTION
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from sampling_protocol import MENU_SUFFIX

SYSTEM = ("You control @. Protect our goal on the left. Judge whether speed or a controlled touch "
          "will help you keep the ball or win the race. Choose one shown button." + MENU_SUFFIX)
TRAFFIC_SYSTEM = ("You control @. Our goal is on the left. When carrying the ball, sprint into an open lane. "
                  "When an opponent is about to meet you, easing off can keep the next touch close. "
                  "A released sprint leaves your direction held. Choose one displayed button." + MENU_SUFFIX)


def closing_distances(s):
    n = s["active"]
    if (not n or s["mode"] != "normal" or s["possession"] != [0,n] or s["ball"][0] >= 0
            or s["ball"][2] > .7 or dist(metres(s["ours"][n]),metres(s["ball"])) > 2.5):
        return
    opponents = [j for j,on in enumerate(s["theirs_active"]) if on]
    if not opponents:
        return
    def nearest(t):
        me = projected(s,"ours",n,t)
        return min(dist(me,projected(s,"theirs",j,t)) for j in opponents)
    gap, future = nearest(0), nearest(4)
    if gap <= 4 and future <= min(2.5,gap):
        return gap,future


def repeated_request(rows, i, key):
    if key != "r":
        return
    s = rows[i]["state"]
    gaps = closing_distances(s)
    if gaps is None:
        return
    reduced = False
    for row in reversed(rows[max(0,i-10):i]):
        old = row["state"]
        if old["active"] != s["active"] or old["possession"] != s["possession"] or old["mode"] != s["mode"] or old["score"] != s["score"]:
            break
        tag = row.get("sprint_touch",{})
        if tag.get("phase") == "ease":
            if row["reply"] != "R":
                return
            reduced = True
            break
        if tag.get("phase") == "carry" and row["reply"] == "r":
            return
    if "sprint" in s["sticky"]:
        if reduced:
            return
        options = "r=keep sprinting | R=ease off for this touch"
        phase = "ease"
    elif reduced:
        options = "r=resume sprint | 5=carry on the same heading at the current speed"
        phase = "carry"
    else:
        return
    gap, future = gaps
    text = (f"@ #{s['active']} has the ball in our half. Nearest opponent {gap:.1f} m away, "
            f"projected {future:.1f} m away in 0.4 s. {options}")
    return text, dict(original=key,phase=phase)


def situation(rows, i, key):
    s = rows[i]["state"]
    n = s["active"]
    if (key not in UNIT or key != held_key(s) or not n or s["mode"] != "normal"
            or s["ball"][0] >= 0 or "sprint" not in s["sticky"] or s["ball"][2] > .65
            or s["possession"] not in ([0, n], [-1, -1])):
        return
    pos = metres(s["ours"][n])
    ball = metres(s["ball"])
    reach = dist(ball, pos)
    if reach > 2.0:
        return
    rivals = [(dist(pos, metres(q)), j) for j,(q,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on]
    if not rivals:
        return
    gap, marker = min(rivals)
    if gap > 2.5:
        return
    # Reconsider speed once in a challenge, without interrupting a requested kick.
    for row in rows[max(0, i-14):i][::-1]:
        prev = row["state"]
        if prev["score"] != s["score"] or prev["mode"] != "normal" or prev["active"] != n:
            break
        if row.get("sprint_touch") or row.get("reply") in ("p","l","h","s"):
            return
    return dict(possession="ours" if s["possession"][0]==0 else "loose", gap=gap, reach=reach, marker=marker)


def choice(rows,i,key,mode):
    if mode=="repeat_in_traffic":
        return repeated_request(rows,i,key)
    facts = situation(rows,i,key)
    if not facts or (mode != "both" and facts["possession"] != mode):
        return
    s=rows[i]["state"]
    mode_text="You control the ball" if facts["possession"]=="ours" else f"The ball is loose {facts['reach']:.1f} m from you"
    text=(f"@ #{s['active']} in our half. {mode_text}. Their #{facts['marker']} is {facts['gap']:.1f} m away. "
          f"You are sprinting {KEY_TO_ACTION[key].replace('_',' ')}. The direction stays held if you ease off. "
          f"R=ease off sprint on the same heading | {key}=keep sprinting this way")
    return text,dict(original=key,phase=facts["possession"])


def messages(game, i):
    rows = game["decisions"]
    tag = rows[i]["sprint_touch"]
    config = game["features"]["contested_sprint"]
    text, expected = choice(rows, i, tag["original"], config["mode"])
    assert expected == tag
    return [dict(role="system", content=config["system"]), dict(role="user", content=text)]


def decide(game, i, choose):
    from passing_target_comparison import decide as usual
    features = game["features"].copy()
    config = features.pop("contested_sprint")
    key = usual(dict(game, features=features), i, choose)
    result = choice(game["decisions"], i, key, config["mode"])
    if not result:
        return key
    text, tag = result
    game["decisions"][i]["sprint_touch"] = tag
    return choose([dict(role="system", content=config["system"]), dict(role="user", content=text)])
