"""Replay eight seconds of the hosted player choosing how to exit a goalward run."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from first_defender_at_loss import reconsider as after_loss
from goalward_kick_context import choose_kick, offer
from hard_evals import CACHE, TRIALS, check, read, signature, verified_game
from lead_contact_policy import decide
from match_store import load_match, save
from replay_contact_angles_on_fresh_hard_duels import folders as archived
from replay_hard_game_choices import measures
from sampling_protocol import defense_sampler, policy_id
from test_counterattack_outlet_context import cached_player
from unranked_defender_options import reconsider as defend
from wide_delivery import reconsider as defend_cross


PARENT = TRIALS / "defender-trailing-ball-v1"
OUT = PARENT / "goalward-kick-replays"
HORIZON = 80


def openings(game):
    rows, ticks = game["decisions"], []
    for i, r in enumerate(rows[:-HORIZON]):
        if ticks and i < ticks[-1] + HORIZON:
            continue
        if offer(r["state"], r["reply"]):
            ticks.append(i)
    return ticks


def engine(path, phase, output=OUT, ranked=False, select_kick=choose_kick, selected_ticks=None, full_match=False, eligible=offer):
    from football_loop import state
    game = verified_game(path.parent, int(path.stem[6:])) if full_match else load_match(path)
    rows, fs = game["decisions"], game["features"]
    if full_match:
        ticks = [next((i for i,r in enumerate(rows) if eligible(r["state"], r["reply"])), None)]
        ticks = [i for i in ticks if i is not None]
    else:
        ticks = openings(game)
    if selected_ticks is not None:
        check(set(selected_ticks) <= set(ticks), "Focal case no longer meets the trigger")
        ticks = sorted(selected_ticks)
    dest = output / phase / path.name.replace("match-", "seed-")
    if not ticks:
        identical = dict(seed=game["seed"], current=game["score"], challenger=game["score"],
                         first_changed_frame=None, decisions=len(rows), source_sha256=signature(path))
        save(dest, {"records": [identical] if full_match else []})
        return
    check("lead_contact" in fs and "first_defender_at_loss" in fs and "defend_wide_delivery" in fs and
          not set(fs).intersection({"pending_outlet_context", "hard_game_read", "carrier_under_pressure",
              "central_carry_cover", "long_carry_screen", "defensive_demonstration_context", "central_runner_cross"}),
          "Unexpected reference policy layers")
    checkpoint = (path.parent / "sampler-checkpoint.txt").read_text().strip()
    records = []
    with sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True) as db, simulator_slot():
        @lru_cache(maxsize=8192)
        def ask(system, text):
            pid = policy_id(defense_sampler(fs, system, checkpoint), system)
            hit = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?", (pid, text)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([system, text]), flush=True)
            return json.loads(input())

        def choose(prompt):
            return ask(prompt[0]["content"], prompt[1]["content"])

        env, keys, ids = setup(game, path)
        try:
            raw, cursor = env.reset()[0], 0
            for start in ticks:
                for r in rows[cursor:start]:
                    if full_match:
                        check(state(raw, 12, fs) == r["state"], "Full-match prefix diverged")
                    raw = env.step(ids[r["action"]])[0][0]
                check(state(raw, 12, fs) == rows[start]["state"], "Archive prefix diverged")
                snap = env.get_state()
                end = len(rows) if full_match else start + HORIZON
                baseline = [r["state"] for r in rows[start + 1:end + 1]]
                if full_match:
                    baseline.append(game["final_state"])
                for i in range(start, end):
                    raw = env.step(ids[rows[i]["action"]])[0][0]
                    check(state(raw, 12, fs) == baseline[i - start], "Original eight-second replay diverged")
                env.set_state(snap)
                raw = env.unwrapped.observation()[0]
                history = rows[:start]
                live = dict(game, decisions=history)
                future, votes, buttons = [], [], []
                changed = False
                for i in range(start, end):
                    s = state(raw, 12, fs)
                    row = dict(frame=i, state=s)
                    history.append(row)
                    k = decide(live, i, choose)
                    k = after_loss(live, i, defend_cross(live, i, k, choose), choose)
                    if "unranked_defender_options" in fs:
                        k = defend(live, i, k, choose)
                    if not changed:
                        check(s == rows[i]["state"] and k == rows[i]["reply"], "Reference hosted policy diverged")
                    action, answers = select_kick(s, k, choose, rank_on_split=ranked)
                    if answers:
                        votes.append(dict(tick=i, original=k, votes=answers, key=action))
                    changed |= k != action
                    row.update(reply=action, action=keys[action])
                    buttons.append(action)
                    raw = env.step(ids[keys[action]])[0][0]
                    future.append(state(raw, 12, fs))
                env.set_state(snap)
                for k, expected in zip(buttons, future, strict=True):
                    check(state(env.step(ids[keys[k]])[0][0], 12, fs) == expected, "New inputs failed native replay")
                record = dict(seed=game["seed"], tick=start, initial=rows[start]["reply"], changes=votes,
                              buttons="".join(buttons), end=state_hash(future[-1]))
                if full_match:
                    record.update(current=game["score"], challenger=future[-1]["score"],
                                  first_changed_frame=next((v["tick"] for v in votes if v["key"] != v["original"]), None),
                                  decisions=len(rows), source_sha256=signature(path))
                else:
                    record.update(usual=measures(baseline, rows[start]["state"]), candidate=measures(future, rows[start]["state"]))
                records.append(record)
                env.set_state(snap)
                raw = env.unwrapped.observation()[0]
                cursor = start
        finally:
            env.close()
    save(dest, dict(records=records))


def main(output=OUT, script=__file__, ranked=False, loft=False):
    output.mkdir(exist_ok=True)
    groups = {"public": [PARENT / f"screen-{i}" / "challenger" for i in (1, 2)], "separate": archived()["test"]}
    sets = {p: [r["seed"] for d in ds for r in read(d / "verified-decisions.json") if r["verified_decisions"] == 3001]
            for p, ds in groups.items()}
    check(len(set(sets["public"] + sets["separate"])) == 80, "Expected 80 distinct full Hard fixtures")
    decision_rule = ("Use the ranking from Inkling's mean token log probability across both orders on a split. "
                     if ranked else "Use Inkling's unanimous answer, otherwise its usual button. ")
    if loft:
        decision_rule += "For lofts show ball velocity, keeper distance and the goalmouth risk before the turn. "
    frozen_json(output / "design.json", dict(fixtures=sets, method="Take the first eligible shot or loft in every "
        "non-overlapping eight-second window, without using the result. Give the original button and an upfield "
        "turn toward the near touchline in both orders each time the danger persists. " + decision_rule +
        "Advance if concessions fall across both groups combined, neither group "
        "concedes more or scores fewer, and the player actually changes a button on each set. The two known "
        "own-goal cases belong to development. The separate archived games assess transfer."))
    result = {}
    for label, folders in groups.items():
        rows = []
        for folder in folders:
            cache = cached_player(folder)
            try:
                paths = [folder / f'match-{r["seed"]}.json' for r in read(folder / "verified-decisions.json")]
                rows.extend(collect(paths, label, cache, output, script))
            finally:
                cache.db.close()
                for client in cache.specialists.values():
                    client.db.close()
        totals = {k: Counter() for k in ("usual", "candidate")}
        for r in rows:
            for k, c in totals.items():
                c.update(r[k])
        changed = sum(any(v["key"] != v["original"] for v in r["changes"]) for r in rows)
        result[label] = dict(positions=len(rows), fixtures=len({r["seed"] for r in rows}),
                             changed=changed, totals=totals)
        save(output / "results.json", result)
        print(label, result[label], flush=True)
    a = sum(r["totals"]["usual"]["goals_against"] for r in result.values())
    b = sum(r["totals"]["candidate"]["goals_against"] for r in result.values())
    passed = b < a and all(r["changed"] and r["totals"]["candidate"]["goals_against"] <= r["totals"]["usual"]["goals_against"]
        and r["totals"]["candidate"]["goals_for"] >= r["totals"]["usual"]["goals_for"] for r in result.values())
    save(output / "decision.json", dict(advance=bool(passed)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
