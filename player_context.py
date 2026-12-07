"""Build the decision Inkling sees and inspect a saved decision from the command line."""

import argparse
import json
from collections import defaultdict
from math import atan2, floor, hypot, pi
from pathlib import Path

ACTIONS = ("idle left top_left top top_right right bottom_right bottom bottom_left "
           "long_pass high_pass short_pass shot sprint release_direction release_sprint "
           "sliding dribble release_dribble").split()
ROLES = "GK CB LB RB DM CM LM RM AM CF".split()
MINIMAP_VIEW = 3
MATCH_VIEW = 4
KEY_VIEW = 5
TABLE_VIEW = 6
REACTIVE_VIEW = 7
TACTICAL_VIEW = 8
MENU_VIEW = 9
DIRECT_VIEW = 10
POSITIONAL_VIEW = 11
EXPERIMENT_VIEW = 12
TABLE_VIEWS = (TABLE_VIEW, REACTIVE_VIEW)
KEY_VIEWS = (KEY_VIEW, *TABLE_VIEWS, TACTICAL_VIEW, MENU_VIEW, DIRECT_VIEW, POSITIONAL_VIEW, EXPERIMENT_VIEW)
MATCH_VIEWS = (MATCH_VIEW, *KEY_VIEWS)
PLAYER_VIEWS = (1, 2, MINIMAP_VIEW, *MATCH_VIEWS)
# The tuple order is the simulator's native action order. Uppercase releases a held toggle.
ACTION_KEYS = ("5", "4", "7", "8", "9", "6", "3", "2", "1",
               "l", "h", "p", "s", "r", "x", "R", "t", "d", "D")
KEY_TO_ACTION = dict(zip(ACTION_KEYS, ACTIONS, strict=True))
TEAM_MARKERS = {"ours": "0123456789T", "theirs": "ABCDEFGHIJK"}
LEGACY_RULES = (
    "You control the active left-team player in Google Research Football. Score in the "
    "right goal (1,0). The pitch extends from x=-1 to 1 and y=-0.42 (top) to +0.42 "
    "(bottom). Team arrays contain [x,y] indexed by player number. Possession is "
    "[team,player], where team -1 is loose, 0 is yours, 1 is theirs. The simulator "
    "applies your action once and then idles until the next decision. Direction, sprint "
    "and dribble persist until changed. A pass aims along your current direction. "
    "Reply with exactly one action name from: " + ", ".join(ACTIONS) + "."
)


def system_prompt(view, scenario, interval, tactics):
    if view in (MENU_VIEW, DIRECT_VIEW, POSITIONAL_VIEW, EXPERIMENT_VIEW):
        from decision_menu import prompt
        return prompt(tactics)
    if view == TACTICAL_VIEW:
        from tactical_context import action_prompt
        return action_prompt(tactics)
    if view == 1:
        rules = LEGACY_RULES
    elif view in MATCH_VIEWS:
        map_key = "Map: @ you, o ball, * you and ball in one cell. Read Ball for possession. "
        if view in TABLE_VIEWS:
            map_key = ("On the minimap, @ always marks the player you control. o marks the ball. "
                       "When they share a cell it displays @ and the shared-cell note lists @ and o. "
                       "Read Ball for possession. ")
        rules = (
            f"Play {scenario} for the left team. Outscore the opponent. You control one player "
            f"and choose one action every {interval} simulator steps. The simulator can switch "
            "your player. Movement direction, sprint and dribble stay held until changed or released. "
            "Idle keeps held controls. A shot aims at their goal. A pass picks a teammate in your "
            "movement direction.\n"
            "Always attack right. All horizontal distances use 100 units from halfway to goal. "
            "Ahead is right, behind is left, and top and bottom refer to the touchlines. "
            "Ball height and vertical speed use the simulator's vertical scale.\n"
            f"{map_key}"
            "0-9 and T are our players #0-10. A-K are opponents #0-10. + means players overlap. "
            "The dotted column (21) is halfway. The middle row (9) joins the goal centers [ ]. "
            "Positions outside the pitch appear at the edge.\n"
        )
        if view in KEY_VIEWS:
            rules += ("Reply with exactly one case-sensitive key. Movement follows a numeric keypad:\n"
                      "7 top-left     8 top      9 top-right\n"
                      "4 left         5 idle     6 right\n"
                      "1 bottom-left  2 bottom   3 bottom-right\n"
                      + ", ".join(f"{key}={action.replace('_', ' ')}"
                                  for key, action in KEY_TO_ACTION.items() if not key.isdigit()) + ".")
        else:
            rules += "Reply with one action name: " + ", ".join(ACTIONS) + "."
    elif view in (2, MINIMAP_VIEW):
        rules = (
            f"Play {scenario} for the left team. Outscore the opponent. You control one player at "
            "a time; control can switch between decisions. Your goal is at (-1,0). Attack (1,0); "
            "the posts span y=-0.044 to +0.044. Top is negative y and bottom is positive y. "
            "Positions are pitch coordinates; ball movement is per simulator step.\n"
            f"Choose one action every {interval} simulator steps. Direction, sprint and dribble "
            "stay held across idle steps; their release actions cancel them. A shot aims at the "
            "opponent's goal. A pass selects a teammate along your movement direction. "
            "The pitch report lists players by distance from you. Recent outcomes describe "
            "what was observed after each decision.\n"
            "Reply with exactly one action name: " + ", ".join(ACTIONS) + "."
        )
        if view == MINIMAP_VIEW:
            rules += ("\nMinimap: attack right. @ is you, o is the ball, * is you and the ball "
                      "in the same cell. Possession is given on the Ball line. Teammates 0-9 "
                      "use their player numbers and T is #10. Opponents A-K are #0-10. "
                      "+ marks overlapping players, : marks halfway, and [ ] mark the goals. "
                      "Objects beyond the pitch are drawn at the nearest edge.")
    else:
        raise ValueError(f"Unknown player view {view}")
    if view == REACTIVE_VIEW:
        rules += ("\nOn each turn identify who controls the ball before choosing a target. "
                  "The bearings at the end are measured from @ and identify movement keys for specific "
                  "targets. Select a target that fits the current possession and phase. Held movement "
                  "continues on idle. Check whether the last movement closed the distance to your target.")
    return rules + "\nTactics: " + tactics


def coords(values):
    return "(" + ",".join(f"{value:g}" if value else "0" for value in values) + ")"


def offset(target, origin):
    return [round(a - b, 3) for a, b in zip(target[:2], origin[:2])]


def players(state, side):
    available = state.get(side + "_active", [True] * len(state[side]))
    return [i for i, playing in enumerate(available) if playing]


def minimap(state, *, always_mark_control=False):
    width, height = 41, 17

    def cell(position):
        x, y = position[:2]
        col = round((x + 1) * (width - 1) / 2)
        row = round((y + 0.42) * (height - 1) / 0.84)
        return min(max(col, 0), width - 1), min(max(row, 0), height - 1)

    occupants = defaultdict(list)
    for side, markers in TEAM_MARKERS.items():
        for number in players(state, side):
            marker = "@" if side == "ours" and number == state["active"] else markers[number]
            occupants[cell(state[side][number])].append(marker)
    occupants[cell(state["ball"])].append("o")

    grid = [[" "] * width for _ in range(height)]
    for row in grid:
        row[width // 2] = ":"
    overlaps = []
    for (col, row), marks in occupants.items():
        if always_mark_control and "@" in marks:
            marker = "@"
        elif "@" in marks and "o" in marks:
            marker = "*"
        elif "o" in marks:
            marker = "o"
        elif "@" in marks:
            marker = "@"
        else:
            marker = marks[0] if len(marks) == 1 else "+"
        grid[row][col] = marker
        if len(marks) > 1 and (always_mark_control or set(marks) != {"@", "o"}):
            overlaps.append(f"({col+1},{row+1})={' '.join(marks)}")

    border = "+" + "-" * width + "+"
    heading = "Pitch (attack ->)"
    if always_mark_control:
        heading += f" | @ = player you control ({player(state, 'ours', state['active'])})"
    lines = [heading, border]
    for row, cells in enumerate(grid):
        left, right = ("[", "]") if row == height // 2 else ("|", "|")
        lines.append(left + "".join(cells) + right)
    lines.append(border)
    if overlaps:
        lines.append("Shared cells (column,row from 1,1 at top left): " + ", ".join(overlaps))
    return "\n".join(lines)


def shirt_and_role(state, side, number):
    roles = state.get(side + "_roles")
    role = " " + ROLES[roles[number]] if roles is not None else ""
    return f"#{number}{role}"


def player(state, side, number):
    return f"{'our' if side == 'ours' else 'their'} {shirt_and_role(state, side, number)}"


def possession(state):
    team, holder = state["possession"]
    if team == -1:
        return "loose"
    if team == 0 and holder == state["active"]:
        return "yours (controlled player)"
    return player(state, "ours" if team == 0 else "theirs", holder)


def outcome(start, action, end):
    return (f"{player(start, 'ours', start['active'])} chose {action}; "
            f"control #{start['active']}->#{end['active']}, "
            f"ball {possession(start)}->{possession(end)}, "
            f"ball xy change {coords(offset(end['ball'], start['ball']))}, "
            f"score {start['score'][0]}-{start['score'][1]}->{end['score'][0]}-{end['score'][1]}")


def pitch_report(state, frame):
    active = state["active"]
    me = state["ours"][active]
    ball = state["ball"]
    held = ", ".join(state["sticky"]) or "none"
    lines = [
        f"Step {frame} | {state['steps_left']} left | score us {state['score'][0]} - them "
        f"{state['score'][1]} | {state['mode']}",
        f"You: {player(state, 'ours', active)} at {coords(me)} | held: {held}",
        f"Ball: {possession(state)} at {coords(ball)} | movement {coords(state['ball_direction'])}",
        f"From you: ball xy offset {coords(offset(ball, me))}, opponent goal xy offset "
        f"{coords(offset((1, 0), me))}",
    ]
    for side, label in (("ours", "Teammates"), ("theirs", "Opponents")):
        roster = players(state, side)
        if roster:
            nearest = min(roster, key=lambda i: hypot(*offset(state[side][i], ball)))
            lines.append(f"Closest to ball ({side}): {player(state, side, nearest)}, "
                         f"distance {hypot(*offset(state[side][nearest], ball)):.3f}")
        others = [i for i in roster if side != "ours" or i != active]
        others.sort(key=lambda i: hypot(*offset(state[side][i], me)))
        lines.append(label + ": " + (", ".join(
            f"{player(state, side, i)} {coords(state[side][i])}" for i in others) or "none"))
    return "\n".join(lines)


def relative_position(target, origin):
    dx, dy = offset(target, origin)
    along = f"{abs(dx)*100:.1f} {'ahead' if dx > 0 else 'behind'}" if dx else "level along pitch"
    across = f"{abs(dy)*100:.1f} {'bottom' if dy > 0 else 'top'}" if dy else "level across"
    return f"{along}, {across}"


def field_position(point):
    x, y = point
    along = f"{abs(x)*100:.1f} into {'their' if x > 0 else 'our'} half" if x else "on halfway"
    across = f"{abs(y)*100:.1f} toward {'bottom' if y > 0 else 'top'}" if y else "level with goal centers"
    return f"{along}, {across}"


def ball_owner(state):
    team, number = state["possession"]
    return "loose" if team == -1 else player(state, "ours" if team == 0 else "theirs", number)


def changes(previous, state):
    if previous is None:
        return "Opening observation."
    active = state["active"]
    if previous["active"] == active:
        control = f"still controlling our #{active}"
    else:
        control = f"control switched from our #{previous['active']} to our #{active}"
    before, now = ball_owner(previous), ball_owner(state)
    if before == now:
        ball = "ball stayed loose" if now == "loose" else f"{now} kept possession"
    else:
        ball = f"possession {before} -> {now}"
    events = [control, ball]
    if previous["score"] != state["score"]:
        events.append("score changed from %d-%d" % tuple(previous["score"]))
    if previous["mode"] != state["mode"]:
        events.append(f"play changed from {previous['mode']} to {state['mode']}")
    return "Since last decision: " + ", ".join(events) + "."


def table_row(marker, label, along, across, gap=""):
    return f"{marker:<3}  {label:<6}  {along:<12}  {across:<19}  {gap}".rstrip()


def position_row(state, side, number, origin, gap=""):
    dx, dy = offset(state[side][number], origin)
    along = f"{abs(dx)*100:.1f} {'ahead' if dx > 0 else 'behind'}" if dx else "level"
    across = f"{abs(dy)*100:.1f} toward {'bottom' if dy > 0 else 'top'}" if dy else "level"
    return table_row(TEAM_MARKERS[side][number], shirt_and_role(state, side, number), along, across, gap)


def bearing(target, origin):
    dx, dy = offset(target, origin)
    if dx == dy == 0:
        return "same pitch position"
    directions = ("6", "3", "2", "1", "4", "7", "8", "9")
    key = directions[floor(atan2(dy, dx) / (pi / 4) + 0.5) % 8]
    return f"{KEY_TO_ACTION[key]} [{key}], {100*hypot(dx, dy):.1f} units"


def decision_cues(state, previous):
    number = state["active"]
    me = state["ours"][number]
    team, holder = state["possession"]
    phase = ("Free ball" if team == -1 else "Defending against the ball carrier" if team == 1
             else "Attacking with the ball at your feet" if holder == number else "Supporting our ball carrier")
    lines = [f"Decision now | {phase} | ball owner: {ball_owner(state)}",
             f"From @ to ball: {bearing(state['ball'], me)}",
             f"From @ to our goal: {bearing((-1, 0), me)} | to their goal: {bearing((1, 0), me)}",
             "Currently held: " + (", ".join(state["sticky"]) or "none")]
    if previous is not None and previous["active"] == number:
        old = 100 * hypot(*offset(previous["ball"], previous["ours"][number]))
        now = 100 * hypot(*offset(state["ball"], me))
        lines.append(f"Your gap to ball: {old:.1f} at last decision -> {now:.1f} now")
    return "\n".join(lines)


def match_report(row, previous, view=MATCH_VIEW):
    state = row["state"]
    active = state["active"]
    me = state["ours"][active]
    ball = state["ball"]
    vx, vy, vz = state["ball_direction"]
    travel = relative_position((vx, vy), (0, 0)) if vx or vy else "no horizontal motion"
    mode = "open play" if state["mode"] == "normal" else state["mode"].replace("_", " ")
    us, them = state["score"]
    lines = [
        f"Step {row['frame']} | {state['steps_left']} steps left | score (us-them) {us}-{them} | {mode}",
        f"You control {player(state, 'ours', active)} | {field_position(me)} | "
        f"held: {', '.join(state['sticky']) or 'none'}",
        changes(previous, state),
        minimap(state, always_mark_control=view in TABLE_VIEWS),
        f"Ball: {possession(state)} | {relative_position(ball, me)} | height {ball[2]:g}",
        f"Ball movement per step: {travel} | vertical {vz:+.3f}",
    ]
    if state["possession"][0] == -1:
        nearest_to_ball = []
        for side in TEAM_MARKERS:
            roster = players(state, side)
            if roster:
                number = min(roster, key=lambda i: hypot(*offset(state[side][i], ball)))
                distance = 100 * hypot(*offset(state[side][number], ball))
                nearest_to_ball.append(f"{player(state, side, number)} at {distance:.1f}")
        lines.append("Closest to loose ball: " + ", ".join(nearest_to_ball))
    lines.append(f"Their goal center: {relative_position((1, 0), me)}")
    opponents = players(state, "theirs")

    def gap(point, number):
        return 100 * hypot(*offset(state["theirs"][number], point))

    if opponents:
        nearest = min(opponents, key=lambda n: gap(me, n))
        pressure = (f"Pressure: {player(state, 'theirs', nearest)} | gap {gap(me, nearest):.1f} | "
                    + relative_position(state["theirs"][nearest], me))
        if (previous and previous["active"] == active and previous["score"] == state["score"]
                and nearest in players(previous, "theirs")):
            old_gap = 100 * hypot(*offset(previous["theirs"][nearest], previous["ours"][active]))
            pressure += f" | same opponent's previous gap {old_gap:.1f}"
        lines.append(pressure)
    else:
        lines.append("Pressure: no opponents on field")
    if view in TABLE_VIEWS and opponents:
        lines.append("Opponent positions relative to you")
        lines.append(table_row("Map", "Player", "Along pitch", "Across pitch"))
        lines.extend(position_row(state, "theirs", n, me) for n in opponents)
    elif view == KEY_VIEW and opponents:
        lines.append("Opponents from you (ahead+, bottom+):")
        for number in opponents:
            dx, dy = offset(state["theirs"][number], me)
            lines.append(f"{TEAM_MARKERS['theirs'][number]}  ({dx*100:+.1f}, {dy*100:+.1f})")
    support = [i for i in players(state, "ours") if i != active]
    support.sort(key=lambda i: hypot(*offset(state["ours"][i], me)))
    if support and view in TABLE_VIEWS:
        lines.append("Teammate positions relative to you, nearest first")
        lines.append(table_row("Map", "Player", "Along pitch", "Across pitch", "Gap to nearest opponent (map ID)"))
    elif support:
        lines.append("Support from you, nearest first\nPlayer | ahead(+)/behind(-) | bottom(+)/top(-) | "
                     "gap to receiver's nearest opponent (map ID)")
    else:
        lines.append("Support: no on-field teammates")
    for number in support:
        position = state["ours"][number]
        marking = "none"
        if opponents:
            marker = min(opponents, key=lambda n: gap(position, n))
            marking = f"{gap(position, marker):.1f} ({TEAM_MARKERS['theirs'][marker]})"
        if view in TABLE_VIEWS:
            lines.append(position_row(state, "ours", number, me, marking))
        else:
            dx, dy = offset(position, me)
            lines.append(f"{player(state, 'ours', number)} | {dx*100:+.1f} | {dy*100:+.1f} | {marking}")
    if view == REACTIVE_VIEW:
        lines.append(decision_cues(state, previous))
    return "\n".join(lines)


def messages_at(game, index):
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("wing_outlet"):
        from outlet_pass_intent import pair
        from wing_outlet_context import SYSTEM
        return pair(SYSTEM, game["decisions"][index]["wing_outlet"]["observation"])
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("box_entry_read"):
        from box_entry_read import messages
        return messages(game,index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("cover_pass_behind_presser"):
        from pass_lane_defense import requests
        return requests(game["decisions"][index]["cover_pass_behind_presser"])[-1][0]
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("reassess_duel_speed"):
        from defensive_duel_speed import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("goalward_kick"):
        from goalward_kick_policy import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("unranked_defender_options"):
        from unranked_defender_options import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("central_runner_cross"):
        from central_runner_cross import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("defensive_demonstration_context"):
        from defensive_demonstration_context import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("long_carry_screen"):
        from long_carry_screen import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("central_carry_cover"):
        from central_carry_cover import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("first_defender_at_loss"):
        from first_defender_at_loss import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("carrier_under_pressure"):
        from carrier_under_pressure import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("hard_game_read"):
        from hard_demonstration_read import messages
        return messages(game, index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("defend_wide_delivery"):
        from wide_delivery import messages
        return messages(game,index)
    if (game["view"] == EXPERIMENT_VIEW and "lead_contact" in game.get("features", {})
            and (game["decisions"][index].get("second_defender") or game["decisions"][index].get("secure_regain_pass")
                 or game["decisions"][index].get("counterattack_assignment") or game["decisions"][index].get("first_progressive_regain")
                 or game["decisions"][index].get("regain_match_read") or game["decisions"][index].get("first_touch_escape_lane")
                 or game["decisions"][index].get("contested_touch_direction") or game["decisions"][index].get("first_touch_control"))):
        from lead_contact_policy import messages
        return messages(game,index)
    if game["view"] == EXPERIMENT_VIEW and game["decisions"][index].get("pending_outlet_context"):
        from pending_outlet_read import messages
        return messages(game,index)
    if (game["view"] == EXPERIMENT_VIEW and "lead_contact" in game.get("features", {})
            and (game["decisions"][index].get("lead_contact") or game["decisions"][index].get("crowded_warning")
                 or game["decisions"][index].get("early_ground_outlet") or game["decisions"][index].get("forward_pass_value")
                 or game["decisions"][index].get("reception_pace") or game["decisions"][index].get("first_ground_pass_aim")
                 or game["decisions"][index].get("recovery_example") or game["decisions"][index].get("pass_delivery"))):
        from lead_contact_policy import messages
        return messages(game,index)
    if (game["view"] == EXPERIMENT_VIEW and "turnover_cover" in game.get("features", {})
            and game["decisions"][index].get("turnover_cover")):
        from turnover_duel import messages
        return messages(game, index)
    if (game["view"] == EXPERIMENT_VIEW and "outlet_pass_intent" in game.get("features", {})
            and game["decisions"][index].get("outlet_intent")):
        from outlet_pass_intent import messages
        return messages(game,index)
    if (game["view"] == EXPERIMENT_VIEW and "contested_sprint" in game.get("features", {})
            and game["decisions"][index].get("sprint_touch")):
        from sprint_contested_touch import messages
        return messages(game, index)
    if (game["view"] == EXPERIMENT_VIEW and "passing_target_comparison" in game.get("features", {})
            and game["decisions"][index].get("target_comparison")):
        from passing_target_comparison import messages
        return messages(game,index)
    if (game["view"] == EXPERIMENT_VIEW and "wide_first_touch" in game.get("features", {})
            and game["decisions"][index].get("wide_carry")):
        from wide_first_touch import messages
        return messages(game,index)
    if (game["view"] == EXPERIMENT_VIEW and "interrupted_pass_aim" in game.get("features", {})
            and game["decisions"][index].get("interrupted_pass")):
        from interrupted_pass_aim import messages
        return messages(game, index)
    if (game["view"] == EXPERIMENT_VIEW and "progressive_onside_outlet" in game.get("features", {})
            and game["decisions"][index].get("outlet_check")):
        from progressive_onside_outlet import messages
        return messages(game, index)
    if (game["view"] == EXPERIMENT_VIEW and "predicted_shot_defense" in game.get("features", {})
            and game["decisions"][index].get("shot_check", {}).get("offered")):
        from predicted_shot_defense import messages
        return messages(game,index)
    if (game["view"] == EXPERIMENT_VIEW and "follow_named_runner" in game.get("features", {})
            and game["decisions"][index].get("runner_track")):
        from follow_named_runner import messages
        choice = messages(game, index)
        if choice is not None:
            return choice
    if (game["view"] == EXPERIMENT_VIEW and "situational_long_review" in game.get("features", {})
            and "pass_review" in game["features"] and "protect_lead_pass" in game["features"]):
        from situational_long_review import policy
        return messages_at(policy(game, index), index)
    if (game["view"] == EXPERIMENT_VIEW and "lead_long_review" in game.get("features", {})
            and "pass_review" in game["features"] and "protect_lead_pass" in game["features"]):
        from lead_long_review import policy
        return messages_at(policy(game, index), index)
    if (game["view"] == EXPERIMENT_VIEW and "early_onside_pass" in game.get("features", {})
            and game["decisions"][index].get("early_reply")):
        from early_onside_pass import messages
        choice = messages(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "protect_lead_pass" in game.get("features", {}):
        from protect_lead_pass import policy
        return messages_at(policy(game, index), index)
    if game["view"] == EXPERIMENT_VIEW and "goal_line_clearance" in game.get("features", {}):
        from goal_line_clearance import messages as clear_goalbound_ball
        choice = clear_goalbound_ball(game, index)
        if choice is not None:
            return choice
    if (game["view"] == EXPERIMENT_VIEW and "release_lane_safety" in game.get("features", {})
            and game["decisions"][index].get("release_reply")):
        from release_lane_safety import messages as review_clear_lane
        choice = review_clear_lane(game, index)
        if choice is not None:
            return choice
    if (game["view"] == EXPERIMENT_VIEW and "kick_release_aim" in game.get("features", {})
            and game["decisions"][index].get("release_reply")):
        from kick_release_aim import messages as review_release
        choice = review_release(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "pass_aim_change" in game.get("features", {}) and game["decisions"][index].get("steering_reply"):
        from pass_aim_change import messages as review_steering
        choice = review_steering(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "pass_review" in game.get("features", {}):
        from pass_review import messages as review_chosen_pass
        choice = review_chosen_pass(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "leave_onside_runner" in game.get("features", {}):
        from leave_onside_runner import messages as leave_for_support
        choice = leave_for_support(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "selective_pass_switch" in game.get("features", {}):
        from selective_pass_switch import messages as consider_switch
        choice = consider_switch(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "handoff_press_read" in game.get("features", {}):
        from handoff_press_read import messages as read_new_defender
        choice = read_new_defender(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "delayed_pass_switch" in game.get("features", {}):
        from delayed_pass_switch import messages as check_automatic_handoff
        choice = check_automatic_handoff(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "pass_defender_assignment" in game.get("features", {}):
        from pass_defender_assignment import messages as assign_pass_defender
        choice = assign_pass_defender(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "contact_speed" in game.get("features", {}):
        from contact_speed import messages as control_first_touch
        choice = control_first_touch(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "contested_outlet" in game.get("features", {}):
        from contested_outlet import messages as play_contested_ball
        choice = play_contested_ball(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "offside_attempt" in game.get("features", {}):
        from offside_attempt import messages as warn_before_pass
        choice = warn_before_pass(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "restart_receiver_risk" in game.get("features", {}):
        from restart_receiver_risk import messages as cover_likely_receiver
        choice = cover_likely_receiver(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "restart_reception" in game.get("features", {}):
        from restart_reception import messages as defend_free_kick
        choice = defend_free_kick(game, index)
        if choice is not None:
            return choice
    if (game["view"] == EXPERIMENT_VIEW and "support_followthrough" in game.get("features", {})
            and "onside_support" in game["features"]):
        from support_followthrough import messages as hold_pass_aim
        choice = hold_pass_aim(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "onside_support" in game.get("features", {}):
        from onside_support import messages as pass_to_support
        choice = pass_to_support(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "contested_clearance" in game.get("features", {}):
        from contested_clearance import messages as clearance_at_contact
        choice = clearance_at_contact(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "onside_windup" in game.get("features", {}):
        from onside_windup import messages as queued_onside_pass
        choice = queued_onside_pass(game, index)
        if choice is not None:
            return choice
    if game["view"] == EXPERIMENT_VIEW and "offside_guard" in game.get("features", {}):
        from offside_guard import messages as guarded_passes
        return guarded_passes(game, index)
    rows = game["decisions"]
    current = rows[index]
    if game["view"] in (TACTICAL_VIEW, MENU_VIEW, DIRECT_VIEW, POSITIONAL_VIEW, EXPERIMENT_VIEW):
        if game["view"] == EXPERIMENT_VIEW:
            keeper = game.get("features", {}).get("keeper_rush")
            if isinstance(keeper, dict) and keeper.get("screening_rule") == "one_on_one":
                from keeper_angle import messages as keeper_angle_messages
                return keeper_angle_messages(game, index)
            if "backward_loft" in game.get("features", {}):
                from backward_loft import messages as loft_messages
                choice = loft_messages(game, index)
                if choice is not None:
                    return choice
            if "return_first_touch" in game.get("features", {}):
                from return_first_touch import messages as first_touch_messages
                choice = first_touch_messages(game, index)
                if choice is not None:
                    return choice
            if "pass_handoff" in game.get("features", {}):
                from pass_handoff import messages as pass_handoff_messages
                choice = pass_handoff_messages(game, index)
                if choice is not None:
                    return choice
            if "escape_touch" in game.get("features", {}):
                from escape_touch import messages as escape_messages
                choice = escape_messages(game, index)
                if choice is not None:
                    return choice
            if "delivery_aim" in game.get("features", {}):
                from delivery_aim import messages as delivery_messages
                choice = delivery_messages(game, index)
                if choice is not None:
                    return choice
            if "wing_service" in game.get("features", {}):
                from wing_service import messages as wing_service_messages
                choice = wing_service_messages(game, index)
                if choice is not None:
                    return choice
            if "possession_routes" in game.get("features", {}):
                from possession_routes import messages as route_messages
                choice = route_messages(game, index)
                if choice is not None:
                    return choice
            if "pursuit_cover" in game.get("features", {}):
                from pursuit_cover import messages as pursuit_cover_messages
                choice = pursuit_cover_messages(game, index)
                if choice is not None:
                    return choice
            if "dribble_pursuit" in game.get("features", {}):
                from dribble_pursuit import messages as pursuit_messages
                choice = pursuit_messages(game, index)
                if choice is not None:
                    return choice
            if "box_edge_choice" in game.get("features", {}):
                from box_edge_choice import messages as box_edge_messages
                choice = box_edge_messages(game, index)
                if choice is not None:
                    return choice
            if "turnover_heading" in game.get("features", {}):
                from turnover_heading import messages as turnover_heading_messages
                choice = turnover_heading_messages(game, index)
                if choice is not None:
                    return choice
            if "field_value_defense" in game.get("features", {}):
                from field_value_defense import messages as field_value_defense_messages
                choice = field_value_defense_messages(game, index)
                if choice is not None:
                    return choice
            if "protect_carry" in game.get("features",{}):
                from protect_carry import messages as protect_carry_messages
                choice=protect_carry_messages(game,index)
                if choice is not None:
                    return choice
            if "pass_gauge" in game.get("features", {}):
                from pass_gauge import messages as pass_gauge_messages
                choice = pass_gauge_messages(game,index)
                if choice is not None:
                    return choice
            if "outlet_windup" in game.get("features", {}):
                from outlet_windup import messages as outlet_windup_messages
                choice = outlet_windup_messages(game,index)
                if choice is not None:
                    return choice
            if "regain_control" in game.get("features", {}):
                from regain_control import messages as control_messages
                choice = control_messages(game,index)
                if choice is not None:
                    return choice
            if "wing_cutback" in game.get("features", {}):
                from wing_cutback import messages as cutback_messages
                choice = cutback_messages(game,index)
                if choice is not None:
                    return choice
            if "exposed_recovery" in game.get("features", {}):
                from exposed_recovery import messages as exposed_messages
                choice = exposed_messages(game,index)
                if choice is not None:
                    return choice
            if "recovery_read" in game.get("features", {}):
                from recovery_read import messages as recovery_read_messages
                choice = recovery_read_messages(game, index)
                if choice is not None:
                    return choice
            if "recovery_sequence" in game.get("features", {}):
                from recovery_sequence import messages as recovery_messages
                cfg = game["features"]["recovery_sequence"]
                allowed = True
                if cfg.get("where") or cfg.get("phase"):
                    from recovery_danger import eligible as eligible_recovery
                    allowed = eligible_recovery(rows, index, cfg)
                if allowed:
                    choice = recovery_messages(game, index)
                    if choice is not None:
                        return choice
            if "regain_loft" in game.get("features", {}):
                from regain_loft import messages as loft_messages
                choice = loft_messages(game, index)
                if choice is not None:
                    return choice
            if "pass_reception_race" in game.get("features", {}):
                from pass_reception_race import messages as race_messages
                choice = race_messages(game, index)
                if choice is not None:
                    return choice
            if "central_regain" in game.get("features", {}):
                from central_regain import messages as central_regain_messages
                choice = central_regain_messages(game, index)
                if choice is not None:
                    return choice
            if "possession_followup" in game.get("features", {}) and "circulation" in game["features"]:
                from possession_pass import messages as followup_messages
                choice = followup_messages(game,index)
                if choice is not None:
                    return choice
            if "regain_distribution" in game.get("features", {}):
                from regain_distribution import messages as distribution_messages
                choice = distribution_messages(game,index)
                if choice is not None:
                    return choice
            if "outlet_clock" in game.get("features", {}) and "circulation" in game["features"]:
                from outlet_clock import messages as clock_messages
                choice = clock_messages(game, index)
                if choice is not None:
                    return choice
            if "circulation_timing" in game.get("features", {}):
                from circulation_timing import messages as circulation_timing_messages
                choice=circulation_timing_messages(game,index)
                if choice is not None:
                    return choice
            if "circulation" in game.get("features", {}):
                from circulation import messages as circulation_messages
                choice=circulation_messages(game,index)
                if choice is not None:
                    return choice
            if "assigned_duel" in game.get("features", {}):
                from assigned_duel import messages as assigned_duel_messages
                choice = assigned_duel_messages(game,index)
                if choice is not None:
                    return choice
            elif "mark_or_press" in game.get("features", {}):
                from mark_or_press import messages as mark_or_press_messages
                choice = mark_or_press_messages(game,index)
                if choice is not None:
                    return choice
            if game.get("features", {}).get("press_continuation"):
                from press_continuation import messages as continued_press_messages
                choice = continued_press_messages(game,index)
                if choice is not None:
                    return choice
            if "defensive_intent" in game.get("features", {}):
                from defensive_intent import messages as defensive_intent_messages
                choice = defensive_intent_messages(game,index)
                if choice is not None:
                    return choice
            if "marking_menu" in game.get("features", {}):
                from guard_receiver import messages as marking_menu_messages
                choice = marking_menu_messages(game,index)
                if choice is not None:
                    return choice
            if "opponent_scout" in game.get("features", {}):
                from opponent_scout import messages as opponent_scout_messages
                choice = opponent_scout_messages(game,index)
                if choice is not None:
                    return choice
            if "pass_destination" in game.get("features", {}):
                from pass_destination import messages as destination_messages
                choice = destination_messages(game,index)
                if choice is not None:
                    return choice
            if "receiver_pressure" in game.get("features", {}):
                from receiver_pressure import messages as receiver_pressure_messages
                choice = receiver_pressure_messages(game,index)
                if choice is not None:
                    return choice
            if "pass_comparison" in game.get("features", {}):
                from pass_comparison import messages as compare_pass_messages
                choice = compare_pass_messages(game,index)
                if choice is not None:
                    return choice
            if "pass_counter_risk" in game.get("features", {}):
                from pass_counter_risk import messages as pass_risk_messages
                choice = pass_risk_messages(game,index)
                if choice is not None:
                    return choice
            if "keeper_closing_time" in game.get("features", {}):
                from keeper_closing_time import messages as keeper_closing_messages
                choice = keeper_closing_messages(game,index)
                if choice is not None:
                    return choice
            if "receive_outlet" in game.get("features", {}):
                from receive_outlet import messages as receive_outlet_messages
                choice = receive_outlet_messages(game,index)
                if choice is not None:
                    return choice
            if "shooting_lane" in game.get("features", {}):
                from shooting_lane import messages as shot_warning_messages
                choice = shot_warning_messages(game,index)
                if choice is not None:
                    return choice
            if "goal_kick_landing" in game.get("features", {}):
                from goal_kick_landing import messages as goal_kick_messages
                choice = goal_kick_messages(game,index)
                if choice is not None:
                    return choice
            if "duel_forecast" in game.get("features", {}):
                from duel_forecast import messages as forecast_messages
                choice = forecast_messages(game, index)
                if choice is not None:
                    return choice
            if "shoulder_challenge" in game.get("features", {}):
                from shoulder_challenge import messages as challenge_messages
                choice = challenge_messages(game,index)
                if choice is not None:
                    return choice
            if "clearance_release" in game.get("features", {}):
                from clearance_release import messages as clearance_release_messages
                choice = clearance_release_messages(game,index)
                if choice is not None:
                    return choice
            if "return_combination" in game.get("features", {}):
                from return_combination import messages as combination_messages
                choice = combination_messages(game,index)
                if choice is not None:
                    return choice
            if "carrier_turn" in game.get("features", {}):
                from carrier_turn import messages as carrier_turn_messages
                choice = carrier_turn_messages(game,index)
                if choice is not None:
                    return choice
            if "return_run" in game.get("features", {}):
                from return_run import messages as return_run_messages
                choice = return_run_messages(game, index)
                if choice is not None:
                    return choice
            if "box_approach" in game.get("features", {}):
                from box_approach import messages as approach_messages
                choice = approach_messages(game, index)
                if choice is not None:
                    return choice
            if "switch_followup" in game.get("features", {}):
                from switch_followup import messages as switch_followup_messages
                choice = switch_followup_messages(game, index)
                if choice is not None:
                    return choice
            if "anticipate_loss" in game.get("features", {}):
                from anticipate_loss import messages as loss_messages
                choice = loss_messages(game, index)
                if choice is not None:
                    return choice
            if "race_decision" in game.get("features", {}):
                from race_decision import messages as race_messages
                choice = race_messages(game, index)
                if choice is not None:
                    return choice
            if "centre_restart" in game.get("features", {}):
                from centre_restart import messages as centre_restart_messages
                choice = centre_restart_messages(game, index)
                if choice is not None:
                    return choice
            if "running_ball" in game.get("features", {}):
                from running_ball import messages as running_ball_messages
                choice = running_ball_messages(game, index)
                if choice is not None:
                    return choice
            if "threatened_carry" in game.get("features", {}):
                from threatened_carry import messages as carry_contact_messages
                choice = carry_contact_messages(game, index)
                if choice is not None:
                    return choice
            if "reachable_handoff" in game.get("features", {}):
                from reachable_handoff import messages as reachable_messages
                choice = reachable_messages(game, index)
                if choice is not None:
                    return choice
            if "transition_handoff" in game.get("features", {}):
                from transition_handoff import messages as handoff_messages
                choice = handoff_messages(game, index)
                if choice is not None:
                    return choice
            if "switch_play" in game.get("features",{}):
                from switch_play import messages as switch_play_messages
                choice = switch_play_messages(game,index)
                if choice is not None:
                    return choice
            if "regain_touch" in game.get("features",{}):
                from regain_touch import messages as regain_messages
                choice = regain_messages(game,index)
                if choice is not None:
                    return choice
            if "carry_pressure" in game.get("features",{}):
                from carry_pressure import messages as carry_messages
                choice = carry_messages(game,index)
                if choice is not None:
                    return choice
            if "onside_passing" in game.get("features",{}):
                if "moving_offside" in game["features"]:
                    from moving_offside import messages as moving_line_messages
                    choice = moving_line_messages(game,index)
                    if choice is not None:
                        return choice
                from onside_passing import messages as onside_messages
                choice = onside_messages(game,index)
                if choice is not None:
                    return choice
            if "restart_flight" in game.get("features",{}):
                from restart_flight import messages as flight_messages
                choice = flight_messages(game,index)
                if choice is not None:
                    return choice
            if "defensive_offside_line" in game.get("features",{}):
                from defensive_offside_line import messages as line_messages
                choice = line_messages(game,index)
                if choice is not None:
                    return choice
            if "marking_board" in game.get("features",{}):
                from marking_board import messages as board_messages
                choice = board_messages(game,index)
                if choice is not None:
                    return choice
            if "marking_assignments" in game.get("features",{}):
                from marking_assignments import messages as marking_messages
                choice = marking_messages(game,index)
                if choice is not None:
                    return choice
            if "recovery_momentum" in game.get("features",{}):
                from recovery_momentum import messages as recovery_messages
                choice = recovery_messages(game,index)
                if choice is not None:
                    return choice
            if "turnover_steps" in game.get("features",{}):
                from turnover_steps import messages as turnover_messages
                choice = turnover_messages(game,index)
                if choice is not None:
                    return choice
            if "central_break" in game.get("features",{}):
                from central_break import messages as break_messages
                choice = break_messages(game,index)
                if choice is not None:
                    return choice
            if "keeper_backpass" in game.get("features",{}):
                from keeper_backpass import messages as backpass_messages
                choice = backpass_messages(game, index)
                if choice is not None:
                    return choice
            if "pass_length" in game.get("features",{}):
                cfg=game["features"]["pass_length"]
                describe_pending="pending_contact_system" in cfg
                if describe_pending and cfg.get("pending_lob_only"):
                    from pending_pass_description import pending
                    prior=pending(game["decisions"],index)
                    describe_pending=prior is not None and prior[1]=="h"
                if describe_pending:
                    from pending_pass_description import messages as pass_messages
                else:
                    from pass_length import messages as pass_messages
                choice=pass_messages(game,index)
                if choice is not None:return choice
            if "effective_play" in game.get("features",{}):
                from effective_play import messages as effective_play_messages
                return effective_play_messages(game,index)
            if "recent_play" in game.get("features",{}):
                from recent_play import messages as recent_play_messages
                return recent_play_messages(game,index)
            if "wing_marking" in game.get("features",{}):
                from wing_marking import messages as marking_messages
                briefing=marking_messages(game,index)
                if briefing is not None:return briefing
            if "winger_cover" in game.get("features",{}):
                from winger_cover import messages as winger_messages
                briefing=winger_messages(game,index)
                if briefing is not None:return briefing
            if "inside_runner" in game.get("features",{}):
                from inside_runner import messages as runner_messages
                briefing=runner_messages(game,index)
                if briefing is not None:return briefing
            if "lead_outlet" in game.get("features",{}):
                from lead_outlet import messages as lead_outlet_messages
                briefing=lead_outlet_messages(game,index)
                if briefing is not None:return briefing
            if "rebound_touch" in game.get("features",{}):
                from rebound_touch import messages as rebound_messages
                briefing=rebound_messages(game,index)
                if briefing is not None:return briefing
            if "goalbound_reception" in game.get("features",{}):
                from goalbound_reception import messages as goalbound_messages
                briefing=goalbound_messages(game,index)
                if briefing is not None:return briefing
            if "danger_outcomes" in game.get("features", {}):
                from danger_outcome_context import messages as outcome_messages
                briefing=outcome_messages(game,index)
                if briefing is not None:
                    return briefing
            if "clearance_heading" in game.get("features", {}):
                from clearance_heading import messages as heading_messages
                briefing=heading_messages(game,index)
                if briefing is not None:
                    return briefing
            if "danger_press" in game.get("features", {}):
                if "receiver" in game["features"]["danger_press"]:
                    from screen_entry import messages as danger_messages
                elif game["features"]["danger_press"].get("band"):
                    from cover_band import messages as danger_messages
                elif game["features"]["danger_press"].get("contain"):
                    from contain_carrier import messages as danger_messages
                else:
                    from danger_press import messages as danger_messages
                briefing = danger_messages(game,index)
                if briefing is not None:
                    return briefing
            if "closest_presser" in game.get("features", {}):
                if "handoff_first_touch" in game["features"]:
                    from handoff_first_touch import messages as presser_messages
                elif "handoff_window" in game["features"]:
                    from handoff_window import messages as presser_messages
                else:
                    from closest_presser import messages as presser_messages
                briefing = presser_messages(game, index)
                if briefing is not None:
                    return briefing
            if "targeted_switch" in game.get("features", {}):
                if "switch_motion_read" in game["features"]:
                    from switch_motion_context import messages as switch_target_messages
                elif "switch_forecast" in game["features"]:
                    from forecast_switch_context import messages as switch_target_messages
                else:
                    from single_player_switch import messages as switch_target_messages
                briefing = switch_target_messages(game,index)
                if briefing is not None:
                    return briefing
            if "midfield_screen" in game.get("features", {}):
                from midfield_screen import messages as midfield_screen_messages
                briefing = midfield_screen_messages(game,index)
                if briefing is not None:
                    return briefing
            if "match_shape" in game.get("features", {}):
                from match_shape_context import messages as match_shape_messages
                return match_shape_messages(game,index)
            if "action_effects" in game.get("features", {}):
                from action_effect_context import messages as action_effect_messages
                return action_effect_messages(game,index)
            if "pass_outcomes" in game.get("features", {}):
                from pass_outcome_context import messages as pass_outcome_messages
                briefing=pass_outcome_messages(game,index)
                if briefing is not None:
                    return briefing
            if "concession_risk" in game.get("features", {}):
                from concession_risk import messages as risk_messages
                return risk_messages(game,index)
            if "spatial_scout" in game.get("features", {}):
                from spatial_scout import messages as spatial_scout_messages
                briefing = spatial_scout_messages(game, index)
                if briefing is not None:
                    return briefing
            if "turnover_press" in game.get("features", {}):
                from turnover_press_context import messages as turnover_press_messages
                briefing = turnover_press_messages(game, index)
                if briefing is not None:
                    return briefing
            if "kick_memory" in game.get("features", {}):
                from kick_memory import messages as kick_memory_messages
                briefing = kick_memory_messages(game, index)
                if briefing is not None:
                    return briefing
            if "ground_reception" in game.get("features", {}):
                from reception_context import messages as reception_messages
                briefing = reception_messages(game, index)
                if briefing is not None:
                    return briefing
            if "mirrored_scout" in game.get("features", {}):
                from mirrored_scout import messages as mirrored_scout_messages
                return mirrored_scout_messages(game, index)
            if "receiver_defense" in game.get("features", {}):
                from receiver_defense_context import messages as receiver_defense_messages
                briefing = receiver_defense_messages(game, index)
                if briefing is not None:
                    return briefing
            if "forecast_defense" in game.get("features", {}):
                from forecast_defense_context import messages as forecast_defense_messages
                briefing = forecast_defense_messages(game, index)
                if briefing is not None:
                    return briefing
            if "field_context_phases" in game.get("features", {}):
                from field_context_phases import messages as field_context_by_phase
                return field_context_by_phase(game, index)
            if "kick_direction" in game.get("features", {}):
                from kick_direction_context import messages as kick_direction_messages
                briefing = kick_direction_messages(game, index)
                if briefing is not None:
                    return briefing
            if "clearance_followthrough" in game.get("features", {}):
                from clearance_followthrough import messages as clearance_followthrough
                briefing = clearance_followthrough(game, index)
                if briefing is not None:
                    return briefing
            if "soft_defender" in game.get("features", {}):
                from soft_defender import messages as defensive_ranking_messages
                briefing = defensive_ranking_messages(game, index)
                if briefing is not None:
                    return briefing
            if "incoming_cross" in game.get("features", {}):
                from aerial_context import messages as incoming_cross_messages
                briefing = incoming_cross_messages(game, index)
                if briefing is not None:
                    return briefing
            if "possession_outlet" in game.get("features", {}):
                from possession_outlet import messages as outlet_messages
                briefing = outlet_messages(game, index)
                if briefing is not None:
                    return briefing
            if "wide_clearance" in game.get("features", {}):
                from clearance_context import messages as clearance_messages
                briefing = clearance_messages(game, index)
                if briefing is not None:
                    return briefing
            if "timed_press_release" in game.get("features",{}):
                from press_release_context import messages as release_messages
                release=release_messages(game,index)
                if release is not None:
                    return release
            if "box_defense" in game.get("features",{}):
                from box_defense import messages as box_messages
                briefing=box_messages(game,index)
                if briefing is not None:
                    return briefing
            if "keeper_release" in game.get("features",{}):
                from keeper_release import report as keeper_release
                cue=keeper_release(current["state"],game["features"]["keeper_release"])
                if cue is not None:
                    return [{"role":"system","content":game["system_prompt"]},{"role":"user","content":cue}]
            if game.get("features",{}).get("live_field"):
                if game["features"]["live_field"]=="match":
                    from match_field_context import messages as match_field_messages
                    return match_field_messages(game,index)
                from live_field_context import messages as field_messages
                return field_messages(game,index)
            if "lead_management" in game.get("features", {}):
                from lead_management import select
                selected,_=select(game,index)
                return messages_at(selected,index)
            if "football_bearings" in game.get("features", {}):
                from bearing_context import messages as bearing_messages
                return bearing_messages(game,index)
            if game.get("features", {}).get("keeper_distribution"):
                from keeper_distribution import report as distribution_report
                cue = distribution_report(current["state"])
                if cue is not None:
                    return [{"role":"system","content":game["system_prompt"]},{"role":"user","content":cue}]
            if "unordered_choices" in game.get("features", {}):
                from choice_context import messages as choice_messages
                defensive = game["features"].get("unordered_by_phase")
                if defensive is None:
                    return choice_messages(game,index)
                s = current["state"]
                if s["mode"] == "normal" and s["possession"][0] != 0 and s["ball"][0] < defensive["to_x"]:
                    return choice_messages(dict(game, system_prompt=defensive["system"]),index)
            if "defensive_choice" in game.get("features",{}):
                from defensive_choice import messages as defensive_choices
                choices=defensive_choices(game,index)
                if choices is not None:
                    return choices
            if "defensive_preferences" in game.get("features",{}):
                from defensive_preferences import messages as competing_defensive_messages
                return competing_defensive_messages(game,index)
            if "demonstration_scout" in game.get("features", {}):
                if game["features"]["demonstration_scout"].get("geometry")=="team_motion":
                    from team_motion import messages as scout_messages
                else:
                    from demonstration_scout import messages as scout_messages
                return scout_messages(game,index)
            if "demonstration_context" in game.get("features", {}):
                from demonstration_context import messages as demonstration_messages
                return demonstration_messages(game,index)
            if "forward_pass_review" in game.get("features", {}):
                features = game["features"].copy()
                cue = features.pop("forward_pass_review")
                base = messages_at(dict(game,features=features),index)
                menu = base[-1]["content"]
                s = current["state"]
                if (s["steps_left"] < 900 and abs(s["score"][0]-s["score"][1]) <= 1
                        and "pass now to open forward receiver" in menu and "carry through open lane" in menu):
                    return [base[0],{"role":"user","content":menu+"\nLate in a close match. "+cue}]
                return base
            if "finishing_forecast" in game.get("features", {}):
                from finishing_forecast import messages as forecast_messages
                return forecast_messages(game,index)
            if "shot_button" in game.get("features", {}):
                from shot_button import messages as shot_messages
                return shot_messages(game,index)
            if "shooting_window" in game.get("features", {}):
                from shooting_window import messages as shooting_messages
                return shooting_messages(game, index)
            if "press_read" in game.get("features", {}):
                from press_read import messages as press_messages
                return press_messages(game, index)
            if "keeper_timing" in game.get("features", {}):
                from keeper_timing import messages as keeper_messages
                return keeper_messages(game, index)
            if "outlet_coaching" in game.get("features", {}):
                from outlet_context import report as outlet_report
                return outlet_report(game, index, game["features"]["outlet_coaching"])
            if "finish_angle" in game.get("features",{}):
                from finishing_angle import messages as shot_messages
                return shot_messages(game,index)
            if "phase_uses" in game.get("features",{}):
                features=game["features"].copy()
                gates=features.pop("phase_uses")
                us,them=current["state"]["score"]
                phase="level" if us==them else "ahead" if us>them else "behind"
                for name,eligible in gates.items():
                    if phase not in eligible:
                        features.pop(name,None)
                return messages_at(dict(game,features=features),index)
            if "keeper_rush" in game.get("features",{}) or "attacking_run" in game.get("features",{}):
                from phase_controls import messages as phase_messages
                return phase_messages(game,index)
            if "defensive_switch" in game.get("features",{}):
                from defensive_switch import messages as switch_messages
                return switch_messages(game,index)
            if "sprint_guidance" in game.get("features", {}):
                from sprint_context import messages as sprint_messages
                return sprint_messages(game, index)
            if game.get("features", {}).get("crossing"):
                from crossing_play import CROSS_GUIDE, report as crossing_report
                text = crossing_report(game, index)
                if text:
                    return [{"role":"system", "content":game["system_prompt"]+"\n"+CROSS_GUIDE},
                            {"role":"user", "content":text}]
            if game.get("features", {}).get("passing_incentive"):
                from passing_incentive import instruction, report as pass_report
                text = pass_report(game, index)
                if text:
                    return [{"role":"system", "content":game["system_prompt"] + "\n" + instruction(game["features"]["passing_incentive"])},
                            {"role":"user", "content":text}]
            if "pressure" in game.get("features", {}):
                from pressure_controls import PRESSURE_RULES
                if "challenge_window" in game["features"]:
                    from challenge_window import report as challenge_report
                    text = challenge_report(current["state"], game["features"]["challenge_window"])
                    if text:
                        return [{"role":"system","content":game["system_prompt"] + "\n" + PRESSURE_RULES},
                                {"role":"user","content":text}]
                if "transition_defense" in game["features"]:
                    from transition_defense import report as transition_report
                    text = transition_report(current["state"], game["features"]["transition_defense"])
                    if text:
                        return [{"role":"system","content":game["system_prompt"] + "\n" + PRESSURE_RULES},
                                {"role":"user","content":text}]
                if "shape" in game["features"]["pressure"]:
                    from coordinated_press import report as pressure_report
                else:
                    from pressure_context import report as pressure_report
                text = pressure_report(current["state"], game["features"]["pressure"])
                if text:
                    return [{"role":"system", "content":game["system_prompt"] + "\n" + PRESSURE_RULES},
                            {"role":"user", "content":text}]
            if "retention" in game.get("features", {}):
                from retention_context import report as retention_report
                previous = rows[index-1]["state"] if index else None
                text = retention_report(current["state"], previous, game["features"]["retention"])
                if text:
                    return [{"role":"system", "content":game["system_prompt"]}, {"role":"user", "content":text}]
            if "clearance" in game.get("features", {}):
                from clearance_context import report as clearance_report
                text = clearance_report(current["state"], game["features"]["clearance"])
                if text:
                    return [{"role":"system", "content":game["system_prompt"]}, {"role":"user", "content":text}]
            if "score_plans" in game.get("features", {}):
                us, them = current["state"]["score"]
                phase = "level" if us == them else "ahead" if us > them else "behind"
                plan = game["features"]["score_plans"][phase]
                return messages_at(dict(game, features=plan), index)
            if "deliberation" in game.get("features", {}):
                from critical_context import messages as critical_messages
                return critical_messages(game, index)
            if "duel" in game.get("features", {}):
                from duel_context import report as duel_report
                previous = rows[index - 1]["state"] if index else None
                return [{"role": "system", "content": game["system_prompt"]},
                        {"role": "user", "content": duel_report(current["state"], previous, game["features"])}]
            if "marking" in game.get("features",{}):
                from marking_context import report as marking_report
                return [{"role":"system","content":game["system_prompt"]},
                        {"role":"user","content":marking_report(current["state"],game["features"])}]
            if "recovery" in game.get("features",{}):
                from recovery_context import report as recovery_report
                previous=rows[index-1]["state"] if index else None
                return [{"role":"system","content":game["system_prompt"]},
                        {"role":"user","content":recovery_report(current["state"],previous,game["features"])}]
            if "interception_forecast" in game.get("features",{}):
                from predicted_intercept import report as forecast_report
                previous=rows[index-1]["state"] if index else None
                return [{"role":"system","content":game["system_prompt"]},
                        {"role":"user","content":forecast_report(current["state"],previous,game["features"])}]
            if "goal_cover" in game.get("features",{}):
                from goal_cover import report as cover_report
                previous=rows[index-1]["state"] if index else None
                return [{"role":"system","content":game["system_prompt"]},
                        {"role":"user","content":cover_report(current["state"],previous,game["features"])}]
            if "pace" in game.get("features",{}):
                from pace_context import report as pace_report
                previous=rows[index-1]["state"] if index else None
                return [{"role":"system","content":game["system_prompt"]},
                        {"role":"user","content":pace_report(current["state"],previous,game["features"])}]
            if "possession_shape" in game.get("features",{}):
                from possession_shape import report as shape_report
                return [{"role":"system","content":game["system_prompt"]},
                        {"role":"user","content":shape_report(current["state"],game["features"])}]
            if "scout" in game.get("features",{}):
                from scouting_report import report as scout_report
                previous = rows[index-1]["state"] if index else None
                return [{"role":"system","content":game["system_prompt"]},
                        {"role":"user","content":scout_report(current["state"],previous,game["features"])}]
            if "specialist" in game.get("features",{}):
                from phase_policy import messages as specialist_messages
                return specialist_messages(game,index)
            if "defending" in game.get("features",{}):
                from defensive_context import report as defensive_report
                previous = rows[index-1]["state"] if index else None
                return [{"role":"system","content":game["system_prompt"]},
                        {"role":"user","content":defensive_report(current["state"],previous,game["features"])}]
            if "situations" in game.get("features",{}):
                from set_piece_context import report as experimental_report
            elif "phases" in game.get("features",{}):
                from game_management import report as experimental_report
            elif "attack" in game.get("features",{}):
                from possession_context import report as experimental_report
            else:
                from match_context import report as experimental_report
            return [{"role":"system","content":game["system_prompt"]},
                    {"role":"user","content":experimental_report(current["state"],game.get("features",{}))}]
        if game["view"] == POSITIONAL_VIEW:
            from positional_context import report
        elif game["view"] == DIRECT_VIEW:
            from direct_play_context import report
        elif game["view"] == MENU_VIEW:
            from decision_menu import report
        else:
            from tactical_context import report
        return [{"role": "system", "content": game["system_prompt"]},
                {"role": "user", "content": report(current["state"])}]
    if game["view"] in MATCH_VIEWS:
        messages = [{"role": "system", "content": game["system_prompt"]}]
        for i in range(max(0, index-3), index+1):
            row = rows[i]
            previous = rows[i-1]["state"] if i else None
            report = match_report(row, previous, game["view"])
            messages.append({"role": "user", "content": report})
            if i < index:
                messages.append({"role": "assistant", "content": row.get("reply", row["action"])})
        return messages
    if game["view"] == 1:
        content = json.dumps(current["state"], separators=(",", ":"))
    elif game["view"] in (2, MINIMAP_VIEW):
        recent = [outcome(rows[i]["state"], rows[i]["action"], rows[i+1]["state"])
                  for i in range(max(0, index-3), index)]
        content = pitch_report(current["state"], current["frame"])
        if game["view"] == MINIMAP_VIEW:
            content += "\n" + minimap(current["state"])
        content += "\nRecent decisions (oldest first):\n" + ("\n".join(recent) or "Opening decision.")
    else:
        raise ValueError(f"Unknown player view {game['view']}")
    return [{"role": "system", "content": game["system_prompt"]},
            {"role": "user", "content": content}]


if __name__ == "__main__":
    from match_store import load_match
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path)
    parser.add_argument("--decision", type=int, default=1, help="Decision number, starting at 1")
    args = parser.parse_args()
    game = load_match(args.match)
    if not 1 <= args.decision <= len(game["decisions"]):
        parser.error("decision number outside this match")
    index = args.decision-1
    review = game["decisions"][index].get("cover_pass_behind_presser")
    if review:
        from pass_lane_defense import requests
        for prompt,answer in requests(review):
            for message in [*prompt,dict(role="assistant",content=answer)]:
                print(message["role"].upper(),message["content"],sep="\n",end="\n\n")
        if game["decisions"][index].get("box_entry_read"):
            for message in messages_at(game,index):
                print(message["role"].upper(), message["content"],sep="\n",end="\n\n")
        print("Applied native key",game["decisions"][index]["reply"])
    else:
        for message in messages_at(game,index):
            print(message["role"].upper(), message["content"], sep="\n", end="\n\n")
