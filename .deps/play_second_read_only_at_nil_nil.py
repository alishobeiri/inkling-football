"""Test the extra defensive read at 0–0, switching to the incumbent once either team scores."""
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
from hard_eval_metrics import comparison
from hard_evals import CACHE, TRIALS, check, first_difference, identity, read, verified_game
from lead_contact_policy import decide
from match_store import save
from sampling_protocol import defense_sampler, policy_id
from test_counterattack_outlet_context import cached_player
from wide_delivery import reconsider as defend_cross


PARENT = TRIALS / "trailing-defender-second-read-v1"
OUT = PARENT / "use-only-at-nil-nil"
TAG = "unranked_defender_options"


def engine(path, phase):
    from football_loop import state
    seed = int(path.stem[6:])
    other = path.parent.parent / "current"
    a, b = verified_game(other, seed), verified_game(path.parent, seed)
    rows = b["decisions"]
    changes = [i for i,r in enumerate(rows) if r.get(TAG) and r[TAG]["original"] != r["reply"]]
    level = [i for i in changes if rows[i]["state"]["score"] == [0,0]]
    lead = [i for i in changes if rows[i]["state"]["score"] != [0,0]]
    first = first_difference(a,b)
    check(first == next(iter(changes), None), "First native action differs from the expected intervention")
    record = dict(seed=seed, current=a["score"], unrestricted=b["score"], decisions=b["frames"])
    if not level:
        record.update(challenger=a["score"], first_changed_frame=None, source="verified incumbent")
    elif not lead:
        record.update(challenger=b["score"], first_changed_frame=first, source="verified unrestricted player")
    else:
        start = lead[0]
        cfg = dict(b["features"])
        cfg.pop(TAG)
        check(cfg == a["features"] and rows[start]["state"]["score"][0] > 0, "Unexpected policy at handoff")
        check(not set(cfg).intersection({"pending_outlet_context","hard_game_read","carrier_under_pressure",
             "central_carry_cover","long_carry_screen","defensive_demonstration_context","central_runner_cross"}),
              "Unexpected incumbent decision layers")
        checkpoint = (other / "sampler-checkpoint.txt").read_text().strip()
        history = rows[:start]
        live = dict(b, decisions=history, features=cfg)
        with sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True) as db, simulator_slot():
            @lru_cache(maxsize=8192)
            def ask(system, text):
                policy = policy_id(defense_sampler(cfg, system, checkpoint), system)
                hit = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?", (policy,text)).fetchone()
                if hit:
                    return json.loads(hit[0])["key"]
                print(json.dumps([system,text]), flush=True)
                return json.loads(input())
            def choose(prompt):
                return ask(prompt[0]["content"],prompt[1]["content"])
            env, keys, ids = setup(live,path)
            buttons, states = [], []
            try:
                raw = env.reset()[0]
                for r in rows[:start]:
                    check(state(raw,12,cfg) == r["state"], "Different 0–0 policy prefix")
                    raw = env.step(ids[r["action"]])[0][0]
                snap = env.get_state()
                for i in range(start,len(rows)):
                    row = dict(frame=i,state=state(raw,12,cfg))
                    history.append(row)
                    key = decide(live,i,choose)
                    key = after_loss(live,i,defend_cross(live,i,key,choose),choose)
                    if i == start:
                        check(row["state"] == rows[i]["state"] and key == rows[i][TAG]["original"],
                              "Different incumbent decision at the handoff")
                    row.update(reply=key,action=keys[key])
                    raw = env.step(ids[keys[key]])[0][0]
                    buttons.append(key)
                    states.append(state(raw,12,cfg))
                env.set_state(snap)
                for k,s in zip(buttons,states,strict=True):
                    check(state(env.step(ids[keys[k]])[0][0],12,cfg) == s, "Different native suffix on replay")
            finally:
                env.close()
        record.update(challenger=states[-1]["score"], first_changed_frame=first, source="verified handoff",
                      handoff_tick=start, buttons="".join(buttons), end=state_hash(states[-1]))
    save(OUT / phase / path.name.replace("match-","seed-"), {"records":[record]})


def main():
    OUT.mkdir(exist_ok=True)
    folds = read(PARENT / "design.json")["screen"]
    frozen_json(OUT / "design.json", dict(fixtures=folds, profiles={a:identity(PARENT / "players" / a)
        for a in ("current","challenger")}, method="Use the second defensive read only at 0–0. Once either "
        "team scores, use the selected incumbent for the rest of the match. Each control comes from one of "
        "the two verified hosted players. Reuse a complete verified trajectory when the chosen rule makes it "
        "identical. Where both phases changed actions, check the full native prefix, play the incumbent from "
        "the first omitted action through the final whistle, then replay all suffix inputs and check every "
        "observation. Evaluate all forty public fixtures against the incumbent with the usual clean-win gate."))
    records = []
    for i,seeds in enumerate(folds,1):
        folder = PARENT / f"screen-{i}" / "challenger"
        cache = cached_player(folder)
        try:
            records.extend(collect([folder / f"match-{s}.json" for s in seeds], "public", cache, OUT, __file__))
        finally:
            cache.db.close()
            for client in cache.specialists.values():
                client.db.close()
    check(len(records)==40 and all(r["decisions"]==3001 for r in records), "Missing matches")
    card = comparison(records)
    save(OUT / "scorecard.json", card)
    print(card["totals"], card["passed"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
