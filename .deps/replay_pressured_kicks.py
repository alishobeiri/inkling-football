"""Change the first attempted aerial or long pass on a contested own-half touch."""
from collections import Counter
import json
from math import dist
from pathlib import Path
import sys

from audit_own_half_losses import OUT as PROJECT
from branch_runner_or_carrier import CACHE, LATEST, PARENT, groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from match_store import save
from protected_pass import support, turn
from regain_distribution import button
from replay_risky_regains import SPAN, engine
from tactical_context import xy

OUT = PROJECT / "pressured-long-and-high-passes"
MODES = ("usual", "outlet", "carry", "outlet_else_carry")


def kick_points(game, stage):
    rows = game["decisions"]
    found = {}
    if stage == "scoring-losses":
        review = json.loads((PROJECT / "fresh20.json").read_text())
        spells = [(e["start"], e["last"]) for e in review["goals"] if e["seed"] == game["seed"]]
    for i in range(1, len(rows) - SPAN):
        row = rows[i]
        if row["reply"] not in ("h", "l"):
            continue
        if stage == "scoring-losses" and not any(a <= i <= b for a, b in spells):
            continue
        if any(i - j < SPAN for j in found):
            continue
        s = row["state"]
        n = s["active"]
        if not n or s["mode"] != "normal" or s["possession"] != [0, n] or s["ball"][0] >= 0:
            continue
        start = i
        while start and i - start < 8:
            prev = rows[start - 1]["state"]
            if prev["possession"] != [0, n] or prev["score"] != s["score"] or prev["mode"] != "normal":
                break
            start -= 1
        if i - start >= 8 or any(r["reply"] in ("p", "h", "l", "s") and r["state"]["active"] == n
                                  for r in rows[start:i]):
            continue
        gap = min(dist(xy(s["ours"][n]), xy(q)) for q, on in zip(s["theirs"], s["theirs_active"]) if on) * 54.4
        if gap > 3:
            continue
        lane = support(s, rows[i-1]["state"])
        if lane and not lane[2]:
            lane = None
        found[i] = dict(shirt=n, x=round(s["ball"][0]*54.4, 2), original=row["reply"],
                        gap=round(gap, 2), age=i-start, target=lane[2] if lane else None,
                        aim=lane[1] if lane else None, turn=turn(s))
    return found


def kick_button(mode, age, state, first, facts):
    if mode == "outlet_else_carry":
        mode = "outlet" if facts["target"] is not None else "carry"
    if mode == "outlet":
        return button("pass", age, state, first, facts)
    if (age < 3 and state["active"] == first["active"] and state["possession"] == first["possession"]
            and state["score"] == first["score"] and state["mode"] == "normal"):
        return facts["turn"]


def kick_outcome(states):
    first = states[0]
    end = next((i for i, s in enumerate(states) if s["mode"] != "normal" or s["score"] != first["score"]
                or s["possession"][0] == 1), len(states))
    own = [i for i, s in enumerate(states[:end]) if s["possession"][0] == 0]
    exit_tick = next((i for i in own if states[i]["ball"][0] >= 0), None)
    lost = end < len(states) and states[end]["mode"] == "normal" and states[end]["score"] == first["score"] and states[end]["possession"][0] == 1
    return dict(kept_three=any(i >= 30 for i in own), kept_five=any(i >= 50 for i in own),
                exit=exit_tick is not None, early_giveaway=lost and end <= 30 and exit_tick is None)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    split = groups()
    cohorts = {"scoring-losses": sorted(LATEST.glob("match-*.json")),
               "development": split["train"][:32], "confirmation": split["test"]}
    assert not ({p.stem for p in cohorts["development"]} & {p.stem for p in cohorts["confirmation"]})
    save(OUT / "design.json", dict(seeds={k: [p.stem for p in v] for k, v in cohorts.items()},
         horizon_seconds=15, methods=list(MODES), eligible="Outfielder in our half, challenger within 3 m, "
         "first kick input in the opening 0.8 seconds of the touch is a high or long pass. Use only "
         "information already available when the original player asks for that button. In ordinary games "
         "take the first eligible event per nonoverlapping window. Compare a named outfield short pass "
         "when available, turning away for up to three ticks, or using the pass with the turn as fallback. "
         "Resume the same Inkling policy afterwards. Select fewer own-half giveaways in 3 seconds and "
         "at least as many controlled exits, no more goals against, and at least 90% of goals for."))
    cache = DecisionCache(CACHE, "", (PARENT / "sampler-checkpoint.txt").read_text().strip())
    eligible = list(MODES[1:])
    try:
        for stage, files in cohorts.items():
            records = collect(files, stage, cache, OUT, __file__)
            totals = {m: Counter() for m in MODES}
            for r in records:
                for m, outcome in r["outcomes"].items():
                    totals[m].update(cases=1, outlet_available=r["facts"]["target"] is not None,
                                     **{k:outcome[k] for k in ("kept_three", "kept_five", "exit", "early_giveaway", "gf", "ga")})
            if stage != "scoring-losses":
                base = totals["usual"]
                eligible = [m for m in eligible if totals[m]["early_giveaway"] < base["early_giveaway"]
                            and totals[m]["exit"] >= base["exit"] and totals[m]["ga"] <= base["ga"]
                            and totals[m]["gf"] >= .9 * base["gf"]]
            save(OUT / (stage + ".json"), dict(totals=totals, eligible=eligible))
            print(stage, totals, eligible, flush=True)
            if not eligible:
                break
        save(OUT / "decision.json", dict(stage=stage, eligible=eligible))
    finally:
        cache.db.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]), sys.argv[3], pressured_kicks=True)
    else:
        run()
