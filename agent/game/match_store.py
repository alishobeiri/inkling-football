"""Archive one player prompt per round and one observation per decision."""

import json
import os
from hashlib import sha256
from tempfile import NamedTemporaryFile


def save(path, value):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as temp:
        try:
            json.dump(value, temp, ensure_ascii=False, separators=(",", ":"))
            temp.write("\n")
            temp.close()
            os.replace(temp.name, path)
        finally:
            if os.path.exists(temp.name):
                os.unlink(temp.name)


def digest(prompt):
    return sha256(prompt.encode()).hexdigest()


def discard_finished_timers(record):
    # The recorded decisions contain every sprint review. These timers belong
    # to the live match and would start a replay in the state reached at full time.
    if "reassess_duel_speed" in record.get("features", {}):
        record.pop("last_braking_duel", None)
        record.pop("speed_recheck", None)
    if "cover_pass_behind_presser" in record.get("features", {}):
        record.pop("lane_cover_memory", None)
    if "box_entry_read" in record.get("features", {}):
        record.pop("box_entry_read_memory", None)
    if record.get("features", {}).get("wing_outlet"):
        record.pop("next_wing_outlet", None)


def load_match(path):
    game = json.loads(path.read_text())
    discard_finished_timers(game)
    if "storage_version" in game:
        if game.pop("storage_version") != 2:
            raise ValueError(f"Unknown match format in {path}")
        prompt = (path.parent / "player.txt").read_text()
        if digest(prompt) != game.pop("prompt_sha256"):
            raise ValueError(f"Player prompt differs from the one used in {path}")
        game["system_prompt"] = prompt
        return game
    # Preserve the exact legacy view for training and replay.
    rows = game["decisions"]
    if not rows or any(a["after"] != b["state"] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Discontinuous or empty legacy trace in {path}")
    game["final_state"] = rows[-1]["after"]
    for row in rows:
        del row["after"]
        if row["reply"] == row["action"]:
            del row["reply"]
    del game["tactics"]  # Already present verbatim in system_prompt.
    game["view"] = 1
    return game


def write_match(path, game):
    record = game.copy()
    discard_finished_timers(record)
    prompt = record.pop("system_prompt")
    archive = path.parent / "player.txt"
    # Publish the complete immutable prompt before any match can reference it.
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as temp:
        try:
            temp.write(prompt)
            temp.close()
            try:
                os.link(temp.name, archive)
            except FileExistsError:
                if archive.read_text() != prompt:
                    raise ValueError(f"Round already contains a different player prompt: {archive}")
        finally:
            os.unlink(temp.name)
    save(path, dict(storage_version=2, prompt_sha256=digest(prompt), **record))


def after(game, index):
    rows = game["decisions"]
    return rows[index+1]["state"] if index+1 < len(rows) else game["final_state"]
