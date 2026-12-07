"""Audit forecasts prospectively, then replay the original and switch buttons for eight seconds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_evals import TRIALS, check, identity, read, signature, verified_game
from incoming_receiver_switch import SHAPE, SYSTEM, incoming, offer
from match_store import save
from replay_first_defender_at_loss import outcomes
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX
from test_counterattack_outlet_context import cached_player


PARENT = TRIALS / "defender-trailing-ball-v1"
OUT = PARENT / "switch-on-predicted-receiver"
METRICS = ("goals_for", "goals_against", "their_box_entry", "stable_regain_by_8s", "our_possession_ticks")


def audit(args):
    phase, path = args
    dest = OUT / "forecasts" / phase / path.name
    if dest.is_file():
        return read(dest)
    seed = int(path.stem[6:])
    game = verified_game(path.parent, seed)
    rows = game["decisions"]
    cfg = game["features"]["defend_wide_delivery"]
    alerts = []
    for t in range(1, len(rows)-80):
        s = rows[t]["state"]
        pred = incoming(rows[t-1]["state"], s, cfg)
        if pred is None:
            continue
        menus = offer(s, rows[t]["reply"], pred)
        actual, delay = None, None
        for j in range(t+1, t+31):
            future = rows[j]["state"]
            if future["score"] != s["score"] or future["mode"] != "normal":
                break
            team, shirt = future["possession"]
            if team >= 0:
                actual, delay = 11*team+shirt, j-t
                break
        alerts.append(dict(tick=t, predicted=pred["index"], actual=actual, delay=delay, menus=menus,
                           key=rows[t]["reply"], confidence=pred["probability"]))
    # Outcome-independent ordering. The withheld match outcomes never enter the selector or the text.
    order = sorted((a for a in alerts if a["menus"]),
                   key=lambda a:sha256(f"early pass switch v1 {seed} {a['tick']}".encode()).digest())
    selected = []
    for a in order:
        if all(abs(a["tick"]-t) >= 80 for t in selected):
            selected.append(a["tick"])
        if len(selected) == 3:
            break
    data = dict(seed=seed, alerts=alerts, selected=sorted(selected))
    save(dest, data)
    return data


def cases(game, phase):
    data = read(OUT/"forecasts"/phase/f'match-{game["seed"]}.json')
    for a in data["alerts"]:
        if a["tick"] in data["selected"]:
            t = a["tick"]
            rows = game["decisions"]
            s = rows[t]["state"]
            pred = incoming(rows[t-1]["state"], s, game["features"]["defend_wide_delivery"])
            menus = offer(s, rows[t]["reply"], pred)
            check(list(menus) == a["menus"] and rows[t]["reply"] == a["key"], "Changed live observation")
            prompts = {name:(system.removesuffix(MENU_SUFFIX)+BALANCED_SUFFIX, menus[0])
                       for name, system in (("anticipate", SYSTEM), ("keep_shape", SHAPE))}
            yield t, "pass in flight", *menus, dict(options=[a["key"], "w"], comparison_prompts=prompts)


def main():
    OUT.mkdir(exist_ok=True)
    paths = {"public": [PARENT/f"screen-{i}/current"/f"match-{s}.json" for i, b in
                        enumerate(read(PARENT/"design.json")["screen"], 1) for s in b],
             "separate": [Path(f) for f in read(PARENT/"learned-goalward-exits/design.json")["fixtures"]["held"][:40]]}
    seeds = {k:[int(p.stem[6:]) for p in v] for k,v in paths.items()}
    check(len({s for v in seeds.values() for s in v}) == 80, "Overlapping opponents")
    check(all(identity(p.parent)==identity(PARENT/"players/current") for ps in paths.values() for p in set(ps)),
          "Different base player")
    frozen_json(OUT/"design.json", dict(fixtures=seeds, context_sha256=signature(Path(__file__).resolve().parents[1]/"incoming_receiver_switch.py"),
        method="At each visible opponent release, ask the existing frozen arrival model who receives. Score "
        "every alert including turnovers and restarts. Offer switch when the predicted runner has a different "
        "nearest outfielder, at least 2.5 m closer than the current one. Exclude conflicts with non-movement "
        "buttons. Select up to three disjoint positions per match without outcomes. Compare usual and forced "
        "switch physically, and two actual hosted prompts ranked across both menu orders. Choose on public "
        "by goals conceded, then goal difference, then regains. Qualify only with at least five actual switches, "
        "no extra conceded or lower goal difference and either fewer concessions or more stable regains with "
        "no more box entries, independently on both public and separate sets."))
    reports = {}
    preds = {}
    for phase, ps in paths.items():
        (OUT/"forecasts"/phase).mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(3) as pool:
            games = list(pool.map(audit, [(phase,p) for p in ps]))
        alerts = [a for g in games for a in g["alerts"]]
        offers = [a for a in alerts if a["menus"]]
        preds[phase] = {k:dict(alerts=len(v), correct=sum(a["predicted"]==a["actual"] for a in v),
                               correct_with_half_second=sum(a["predicted"]==a["actual"] and a["delay"]>=5 for a in v))
                        for k,v in (("all", alerts),("offered",offers))}
        preds[phase]["sampled"] = sum(len(g["selected"]) for g in games)
        save(OUT/"forecast-results.json", preds)
        print(phase,"receiver forecast",preds[phase],flush=True)
    for phase, ps in paths.items():
        cache = cached_player(ps[0].parent)
        try:
            records = collect(ps,phase,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        by_arm = {}
        for name in ("usual","switch","anticipate","keep_shape"):
            totals = Counter()
            for r in records:
                choice = r["choices"][name]
                totals["switches"] += int(choice=="w")
                values = r["arms"][choice]["outcomes"]
                totals.update({k:values[k] for k in METRICS})
            by_arm[name] = dict(totals)
        reports[phase] = dict(positions=len(records), groups=by_arm)
        save(OUT/"replay-results.json", reports)
        print(phase, reports[phase], flush=True)
        base = by_arm["usual"]
        def passes(v):
            return (v["switches"] >= 5 and v["goals_against"] <= base["goals_against"] and
                    v["goals_for"]-v["goals_against"] >= base["goals_for"]-base["goals_against"] and
                    (v["goals_against"] < base["goals_against"] or
                     (v["stable_regain_by_8s"] > base["stable_regain_by_8s"] and v["their_box_entry"] <= base["their_box_entry"])))
        if phase == "public":
            eligible = [k for k in ("anticipate","keep_shape") if passes(by_arm[k])]
            selected = min(eligible, key=lambda k:(by_arm[k]["goals_against"], -by_arm[k]["goals_for"],
                                                    -by_arm[k]["stable_regain_by_8s"])) if eligible else None
            frozen_json(OUT/"selected.json", dict(prompt=selected))
        else:
            selected = read(OUT/"selected.json")["prompt"]
            save(OUT/"decision.json", dict(prompt=selected, advance=bool(selected and passes(by_arm[selected]))))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        phase = sys.argv[3]
        replay_menus(Path(sys.argv[2]), phase, OUT, lambda g:cases(g,phase), (), outcomes,
                     diagnostic_buttons={"switch": "w"})
    else:
        main()
