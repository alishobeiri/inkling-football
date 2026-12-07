"""Test whether movement commands pull the selected keeper out when a teammate has cover."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from statistics import median

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from passing_targets import held_key
from shot_preparation import metres
from test_defender_before_keeper import OUT, archives


def cover(state):
    if state["mode"] != "normal" or state["active"] != 0 or state["possession"][0] == 0:
        return None
    ball = metres(state["ball"])
    keeper = metres(state["ours"][0])
    options = [(dist(metres(pos), ball), shirt) for shirt, (pos, on) in
               enumerate(zip(state["ours"], state["ours_active"])) if shirt and on]
    nearest, shirt = min(options)
    if nearest + 0.5 >= dist(keeper, ball):
        return None
    return shirt, nearest


def replay(path):
    from football_loop import state
    game = load_match(path)
    rows = game["decisions"]
    starts = {}
    for i, row in enumerate(rows[:-51]):
        current = row["state"]
        if row["reply"] not in ("3", "6", "9") and held_key(current) not in ("3", "6", "9"):
            continue
        covered = cover(current)
        if covered and (not starts or i - max(starts) >= 25):
            starts[i] = covered
    if not starts:
        return []
    events = []
    with simulator_slot():
        env, keys, ids = setup(game, path)
        try:
            raw = env.reset()[0]
            for i, row in enumerate(rows[:max(starts) + 1]):
                if i in starts:
                    initial = row["state"]
                    assert state(raw, 12, game["features"]) == initial
                    snap = env.get_state()
                    traces = {}
                    for mode in ("usual", "release_direction", "retreat", "switch"):
                        env.set_state(snap)
                        current = initial
                        positions = []
                        active = []
                        edited = 0
                        for j in range(15):
                            key = rows[i + j]["reply"]
                            if j < 6 and mode != "usual" and cover(current):
                                if mode == "switch" and j == 0:
                                    key = "w"
                                if mode == "retreat":
                                    key = "4"
                                if mode == "release_direction":
                                    key = "x"
                            edited += key != rows[i + j]["reply"]
                            updated = env.step(ids[keys[key]])[0][0]
                            current = state(updated, 12, game["features"])
                            if mode == "usual":
                                assert current == rows[i + j + 1]["state"]
                            positions.append(float(updated["left_team"][0][0]) * 54.4)
                            active.append(current["active"])
                        traces[mode] = dict(x=positions, active=active, edited=edited)
                    env.set_state(snap)
                    nearest, gap = starts[i]
                    start_x = float(raw["left_team"][0][0]) * 54.4
                    base = traces["usual"]["x"]
                    results = {}
                    for mode, trace in traces.items():
                        results[mode] = dict(max_advance_m=round(max([start_x, *trace["x"]]) - start_x, 3),
                            largest_position_difference_m=round(max(abs(a-b) for a,b in zip(base, trace["x"])), 3),
                            peak_reduction_m=round(max([start_x,*base])-max([start_x,*trace["x"]]), 3),
                            first_selected=trace["active"][0], edited=trace["edited"])
                    last = next((r["state"]["possession"] for r in reversed(rows[max(0, i-30):i])
                                 if r["state"]["possession"][0] >= 0), None)
                    events.append(dict(seed=game["seed"], tick=i, nearest=nearest, gap_m=round(gap,2),
                        starting_button=row["reply"], possession=initial["possession"],
                        last_possession=last, conceded_in_5s=rows[i+50]["state"]["score"][1]>initial["score"][1],
                        arms=results))
                raw = env.step(ids[row["action"]])[0][0]
        finally:
            env.close()
    return events


def summarize(events):
    report = {}
    for mode in ("usual", "release_direction", "retreat", "switch"):
        data = [e["arms"][mode] for e in events]
        report[mode] = dict(spells=len(data), advanced_over_half_metre=sum(d["max_advance_m"]>.5 for d in data),
            position_changed_half_metre=sum(d["largest_position_difference_m"]>.5 for d in data),
            peak_reduced_half_metre=sum(d["peak_reduction_m"]>.5 for d in data),
            median_peak_reduction_m=median(d["peak_reduction_m"] for d in data) if data else None,
            switched_to_closer_teammate=sum(e["arms"][mode]["first_selected"]==e["nearest"] for e in events))
    return report


if __name__ == "__main__":
    paths = list(archives())
    with ProcessPoolExecutor(max_workers=3) as pool:
        events = [e for matches in pool.map(replay, paths) for e in matches]
    report = dict(games=len(paths), spells=len(events),
        after_keeper_possession=sum(e["last_possession"]==[0,0] for e in events),
        followed_by_goal_against_in_5s=sum(e["conceded_in_5s"] for e in events),
        all=summarize(events), near_ball=summarize([e for e in events if e["gap_m"]<=8]))
    save(OUT/"selected-keeper-replays.json", dict(report=report, events=events))
    print(report, flush=True)
