"""Trace the first live possession after each restart and the counterattack after a quick loss."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from match_store import load_match, save
from replay_box_entry_choices import fixtures
from shot_preparation import M, metres
from trace_unbroken_attacks_after_restarts import OUT as CONTACT


OUT = CONTACT / "including-the-first-counterattack"


def counterattack(states, live, initial_score, team):
    """Allow four seconds to lose the restart, then follow the opponent until the attack resolves."""
    first_loss = None
    runs = [0, 0]
    box = False
    end = min(len(states), live + 301)
    for t in range(live, end):
        s = states[t]
        if s["score"] != initial_score:
            conceded = s["score"][1 - team] > initial_score[1 - team]
            return dict(loss=first_loss, box=box, end=t, goal=conceded, reason="goal")
        if s["mode"] != "normal":
            return dict(loss=first_loss, box=box, end=t, goal=False, reason="stoppage")
        side = s["possession"][0]
        for j in (0, 1):
            runs[j] = runs[j] + 1 if side == j else 0
        if first_loss is None:
            if runs[1 - team] >= 3:
                first_loss = t - 2
            elif t - live >= 42:
                return dict(loss=None, box=False, end=t, goal=False, reason="no early loss")
        if first_loss is not None:
            if runs[team] >= 3:
                return dict(loss=first_loss, box=box, end=t, goal=False, reason="recovered")
            if side == 1 - team:
                x, y = metres(s["ball"])
                box |= (x if team else -x) >= M - 16.5 and abs(y) <= 20.2
    return dict(loss=first_loss, box=box, end=end - 1, goal=False,
                reason="full time" if end == len(states) else "30 seconds")


def fixture(job):
    group, path = job
    native = read(CONTACT / group / path.name)
    logged = read(CONTACT.parent / group / path.name)
    check(native["source"] == logged["source"] == signature(path), "Different match in restart sources")
    game = load_match(path)
    states = [r["state"] for r in game["decisions"]] + [game["final_state"]]
    by_start = {(e["tick"], e["mode"]): e for e in logged["events"]}
    events = []
    credited = set()
    for e in native["events"]:
        key = (e["tick"], e["mode"])
        known = by_start.get(key, {})
        source = "physical kick"
        if e.get("ambiguous"):
            if "team" not in known:
                events.append(dict(tick=e["tick"], mode=e["mode"], ambiguous=True))
                continue
            e = known
            source = "observed taker"
        if "team" in known:
            check(e["team"] == known["team"], "Restart side disagrees across sources")
        live = e["tick"]
        while live < len(states) and states[live]["mode"] != "normal":
            live += 1
        if live == len(states):
            events.append(dict(tick=e["tick"], mode=e["mode"], ambiguous=True))
            continue
        if "live" in e:
            check(e["live"] == live, "Restart transition differs")
        result = counterattack(states, live, e["score"], e["team"])
        direct = e["scored"]
        against_us = (e["team"] == 1 and direct) or (e["team"] == 0 and result["goal"])
        if against_us:
            goal_tick = e["end_tick"] if e["team"] == 1 else result["end"]
            check(states[goal_tick]["score"][1] == 1 and goal_tick not in credited, "Duplicated first concession")
            credited.add(goal_tick)
        events.append(dict(tick=e["tick"], live=live, mode=e["mode"], source=source, team=e["team"],
                           direct=direct, first_control=e["first_live_side"], counter=result))
    check(len(credited) <= int(native["conceded"]), "A match has more than one attributed first concession")
    return dict(seed=native["seed"], first_concessions=int(native["conceded"]), first_after_restart=len(credited),
                events=events)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT / "design.json", dict(code=signature(Path(__file__)),
        method="Join physical restart releases and independently observed set-piece takers by exact seed, "
        "tick and restart type. Keep unidentified events as unknown. While the clean sheet is intact, "
        "count goals on the direct restart possession and follow a loss in the first four seconds "
        "through the ensuing counterattack, for at most thirty seconds from the restart. Stop on a goal, "
        "stoppage, or three ticks of recovered possession. Attribute any first concession at most once."))
    all_paths = fixtures()
    for group in ("public", "archived"):
        paths = all_paths[group]
        while not (CONTACT / (group + "-report.json")).exists():
            sleep(4)
        with ProcessPoolExecutor(3) as pool:
            games = list(pool.map(fixture, [(group, p) for p in paths]))
        counts = defaultdict(Counter)
        unknown = Counter()
        for g in games:
            for e in g["events"]:
                if e.get("ambiguous"):
                    unknown[e["mode"]] += 1
                    continue
                c = e["counter"]
                label = ("their " if e["team"] else "our ") + e["mode"]
                counts[label].update(events=1, direct_goals=e["direct"], early_losses=c["loss"] is not None,
                                     counter_box=c["box"], counter_goals=c["goal"])
        report = dict(matches=len(games), first_concessions=sum(g["first_concessions"] for g in games),
                      first_after_restart=sum(g["first_after_restart"] for g in games), unknown=unknown,
                      counts=counts, games=games)
        save(OUT / (group + "-report.json"), report)
        print(group, report["first_after_restart"], "/", report["first_concessions"], dict(unknown), flush=True)


if __name__ == "__main__":
    main()
