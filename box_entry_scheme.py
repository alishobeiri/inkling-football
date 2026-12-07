"""Choose whether to use extra box-entry coaching at the first defensive disagreement."""
from pathlib import Path

from box_entry_read import reconsider as compare_movements
from hard_event_metrics import screened
from match_store import digest


def runtime():
    return {name:digest(Path(__file__).with_name(name+".py").read_text())
            for name in ("box_entry_scheme", "hard_event_metrics", "shot_preparation")}


def reconsider(game, index, usual, choose):
    memory = game.setdefault("box_entry_read_memory", {})
    if memory.get("use_box_coach") is False:
        return usual
    key = compare_movements(game, index, usual, choose)
    if key == usual or "use_box_coach" in memory:
        return key
    row = game["decisions"][index]
    state = row["state"]
    carrier = state["possession"][1]
    covered = any(on and screened(state, shirt, carrier)
                  for shirt, on in enumerate(state["ours_active"]) if shirt)
    memory["use_box_coach"] = not covered
    if covered:
        row["box_entry_declined"] = dict(**row.pop("box_entry_read"), answer=key)
        return usual
    return key
