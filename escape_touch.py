"""Offer a single escape turn and an immediate return pass in a crowded buildup."""
from phase_controls import keys_for, options
from possession_routes import read as route_read, recycled
from sampling_protocol import displayed_keys


def first_retreat(rows, index):
    """Locate the first backward movement command in this player's current possession."""
    current = rows[index]["state"]
    earliest = None
    for tick in range(index - 1, -1, -1):
        row = rows[tick]
        state = row["state"]
        if (state["mode"] != "normal" or state["score"] != current["score"]
                or state["active"] != current["active"] or state["possession"] != current["possession"]):
            break
        if row["reply"] in ("1", "4", "7"):
            earliest = tick
    return earliest


def read(game, index):
    rows = game["decisions"]
    state = rows[index]["state"]
    if state["mode"] != "normal" or not state["active"] or state["possession"] != [0, state["active"]]:
        return None
    features = game["features"].copy()
    settings = features.pop("escape_touch")

    def route(mode):
        return route_read(dict(game, features=dict(features, possession_routes=dict(
            mode=mode, system=settings["system"]))), index)

    if state["ball"][0] > .4:
        return route("cross")
    previous_turn = first_retreat(rows, index)
    if previous_turn is None:
        return route("recycle")
    if previous_turn == index - 1:
        menu = route("recycle")
        if menu and menu[3].get("p") == "back_pass":
            if len(menu[3]) == 1:
                return menu
            from player_context import messages_at
            ordinary = messages_at(dict(game, features=features), index)[-1]["content"]
            labels = displayed_keys(ordinary, keys_for(*options(features)))
            target = recycled(state, rows[index - 1]["state"], require_block=False)
            labels["p"] = target["p"][1]
            if len(labels) == 1:
                return None
            buttons = " | ".join(f"{key}={label.replace('_', ' ')}" for key, label in sorted(labels.items()))
            return "You face a safe return pass. " + buttons, menu[1], tuple(labels), {"p": "back_pass"}


def briefing(game, index):
    offer = read(game, index)
    return offer[:3] if offer else None


def messages(game, index):
    offer = read(game, index)
    if offer:
        return [dict(role="system", content=game["features"]["escape_touch"]["system"]),
                dict(role="user", content=offer[0])]
