"""Check keeper-pass predictions against actual kick targets, touches and untouched goals."""
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from attribute_native_offside_touches import replay_touches
from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature, verified_game
from match_store import save
from offside_attempt import initial_request
from pass_release_routes import route
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from short_pass_projection import UNIT, projected
from shot_preparation import M, metres
from trace_our_last_pass_before_a_concession import OUT as PARENT


OUT = PARENT / "all-short-outlets"
HORIZON = 50


def line_at_goal(origin, target):
    """Lateral offset on the goal line if a ground ball continues beyond its recipient."""
    x, y = origin
    dx = target[0] - x
    if dx >= 0 or target[0] < -M or x <= -M:
        return None
    return y + (-M-x) / dx * (target[1]-y)


def physical_log(lines):
    selected = {}
    touches = []
    for line in lines:
        tag, *values = line.split()
        if tag not in ("T", "P"):
            continue
        tick, ms, team, shirt, action = map(int, values[:5])
        if tag == "P":
            selected[ms, team, shirt, action] = int(values[7])
        else:
            touches.append(dict(tick=tick, ms=ms, team=team, shirt=shirt, action=action, kind=int(values[5])))
    for touch in touches:
        touch["target"] = selected.get(tuple(touch[k] for k in ("ms", "team", "shirt", "action")))
    check(touches == sorted(touches, key=lambda t: (t["tick"],t["ms"])), "Touches out of order")
    return touches


def requests(rows):
    for tick, row in enumerate(rows[:len(rows)-HORIZON+1]):
        s = row["state"]
        if (row["reply"] != "p" or not s["active"] or s["score"][1] or not 0 < M+metres(s["ball"])[0] <= 35
                or not initial_request(rows, tick)):
            continue
        aim = held_key(s)
        guess = route(s, aim, "p") if aim in UNIT else None
        offset = line_at_goal(metres(s["ball"]), projected(s, "ours", 0, 4))
        yield dict(tick=tick, passer=s["active"], predicted=guess["shirt"] if guess else None, keeper_line=offset)


def resolve(request, states, touches, ticks):
    start, passer = request["tick"], request["passer"]
    score = states[start]["score"]
    end = next((t for t in range(start+1,start+HORIZON+1)
                if states[t]["score"] != score or states[t]["mode"] != "normal"), start+HORIZON)
    result = dict(**request, kick=None, first_touch=None, direct_goal=False)
    # A deliberate kick, a touch from another player, or a restart ends the unambiguous link to this request.
    for idx in range(bisect_left(ticks, start), len(touches)):
        touch = touches[idx]
        if touch["tick"] >= min(end,start+16) or (touch["team"],touch["shirt"]) != (0,passer):
            break
        if touch["kind"] != 0 or touch["action"] not in (4,5,6,7,8):
            continue
        if touch["action"] != 4:
            break
        result["kick"] = touch
        later = touches[idx+1] if idx+1 < len(touches) else None
        if later and later["tick"] < end:
            result["first_touch"] = later
        result["direct_goal"] = result["first_touch"] is None and states[end]["score"][1] > score[1]
        break
    return result


def inspect(job):
    group, path = job
    dest = OUT/group/path.name
    stamp = signature(path)
    if dest.is_file():
        result = read(dest)
        check(result["source"] == stamp, "Source match changed")
        return result
    game = verified_game(path.parent,int(path.stem[6:]))
    rows = game["decisions"]
    events = list(requests(rows))
    states = [row["state"] for row in rows]+[game["final_state"]]
    touches = physical_log(replay_touches(path,game,{r["tick"] for r in events},True)) if events else []
    ticks = [e["tick"] for e in touches]
    records = [resolve(e,states,touches,ticks) for e in events]
    kick_ids = [v["kick"]["ms"] for v in records if v["kick"]]
    check(len(kick_ids) == len(set(kick_ids)), "A physical kick was attributed to two requests")
    result = dict(seed=game["seed"],source=stamp,events=records)
    save(dest,result)
    return result


def summarize(games):
    totals = Counter(matches=len(games))
    for game in games:
        for row in game["events"]:
            predicted = row["predicted"]
            k = row["kick"]
            totals.update(requests=1, forecasts=int(predicted is not None), forecast_keeper=int(predicted==0))
            if not k:
                continue
            totals["physical_short_passes"] += 1
            if k["target"] is None:
                continue
            keeper = k["target"] == 0
            touch = row["first_touch"]
            totals.update(known_targets=1, comparable=int(predicted is not None), correct=int(predicted==k["target"]),
                          predicted_keeper_with_known_target=int(predicted==0), actual_keeper=int(keeper),
                          predicted_and_actual_keeper=int(predicted==0 and keeper))
            if keeper:
                totals.update(keeper_received_first=int(bool(touch and (touch["team"],touch["shirt"])==(0,0))),
                              rival_touched_first=int(bool(touch and touch["team"]==1)),
                              untouched_goal=int(row["direct_goal"]))
                y = row["keeper_line"]
                if y is not None and abs(y)<=3.66:
                    totals.update(keeper_line_through_goal=1, untouched_goal_on_line=int(row["direct_goal"]))
    return totals


def main():
    groups = {name:paths for name,paths in fixtures().items() if name in ("public","archived")}
    focal_manifest = read(PARENT/"paired-ground-passes.json")
    focal_seeds = {e["seed"] for e in focal_manifest["records"]}
    check(focal_seeds.isdisjoint(int(p.stem[6:]) for ps in groups.values() for p in ps),"Focal own goals appear in evaluation")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(fixtures={k:list(map(str,v)) for k,v in groups.items()},
        evaluator=signature(Path(__file__)),route=signature(Path(route.__code__.co_filename)),excluded_focal=sorted(focal_seeds),
        method="While our clean sheet is intact, take all initial outfielder short-pass requests within 35 m of our goal "
               "with five seconds of follow-up. Compare the forecast target at the button press with the native target at "
               "foot contact, then record the next physical touch or an untouched goal. Include successful passes, "
               "unsuccessful requests and forecasts pointing away from the keeper. A straight line through the "
               "projected keeper is an observable geometric indicator, not a simulated ball trajectory."))
    results = {}
    with ProcessPoolExecutor(2) as pool:
        for name in ("public","archived"):
            (OUT/name).mkdir(exist_ok=True)
            games = list(pool.map(inspect,[(name,p) for p in groups[name]]))
            results[name] = summarize(games)
            save(OUT/"results.json",results)
            print(name,results[name],flush=True)


if __name__ == "__main__":
    main()
