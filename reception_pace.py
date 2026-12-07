"""Choose a carrying speed on a contested reception without changing the held direction."""
from math import dist

from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected, UNIT

SYSTEM = ("You control @. We defend the left goal. Choose a pace for this recovery. "
          "When challenged from ahead, a shorter touch can help protect the ball. "
          "If the opponent is chasing from behind and there is space ahead, use your pace. "
          "Both buttons keep you moving on the same heading. Choose one." + MENU_SUFFIX)


def offer(rows, index, original):
    if index < 1:
        return
    s = rows[index]["state"]
    n = s["active"]
    if (not n or s["possession"] != [0, n] or s["mode"] != "normal" or s["ball"][0] >= 0
            or s["ball"][2] > .8):
        return
    head = held_key(s)
    if head is None or original not in (head, "r", "5"):
        return
    sprint = "sprint" in s["sticky"]
    # A second decision is possible only if the same player kept possession and
    # now wants to accelerate after choosing a lighter first touch.
    if not sprint and original != "r":
        return
    previous = rows[index-1]["state"]
    if previous["mode"] != "normal" or previous["score"] != s["score"]:
        return
    if previous["possession"] != [0, n]:
        if not sprint:
            return
        phase = "first touch"
    else:
        if sprint:
            return
        for old in reversed(rows[max(0, index-10):index]):
            prior = old["state"]
            if prior["active"] != n or prior["possession"] != [0, n] or prior["mode"] != "normal":
                return
            tag = old.get("reception_pace")
            if tag and tag["phase"] == "first touch" and old["reply"] == "R":
                break
            if tag or old.get("reply") in ("l", "h", "p", "s"):
                return
        else:
            return
        phase = "next acceleration"
    body = projected(s, "ours", n, 0)
    rivals = [projected(s, "theirs", j, 0) for j, on in enumerate(s["theirs_active"]) if on]
    if not rivals:
        return
    enemy = min(rivals, key=lambda p: dist(body, p))
    gap = dist(body, enemy)
    if phase == "first touch" and gap > 3:
        return
    ux, uy = UNIT[head]
    along = (enemy[0]-body[0])*ux + (enemy[1]-body[1])*uy
    angle = "ahead" if along > .45*gap else "behind" if along < -.45*gap else "beside you"
    # Check the distance from the expected running segment, including crossing opponents.
    lane = min(dist((body[0]+ux*t, body[1]+uy*t), projected(s, "theirs", j, t))
               for t in (2, 4, 6) for j, on in enumerate(s["theirs_active"]) if on)
    alternative = "R" if sprint else "5"
    options = [f"{original}=" + ("keep sprinting" if sprint else "accelerate"),
               f"{alternative}=" + ("ease off sprint and carry" if sprint else "keep carrying at this pace")]
    if (n + s["steps_left"]) % 2:
        options.reverse()
    text = (f"Own half, {phase}. @ is carrying {KEY_TO_ACTION[head].replace('_', ' ')}. "
            f"Closest opponent {round(2*gap)/2:g} m away, {angle}. "
            f"Estimated clearance on the next six metres of that run {round(2*lane)/2:g} m. "
            + " | ".join(options))
    return text, dict(original=original, options=[original, alternative], phase=phase, heading=head)
