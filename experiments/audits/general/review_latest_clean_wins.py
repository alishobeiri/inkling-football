"""Audit the most recent paired medium batch against replayed native contacts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from compare_interrupted_clearance import OUT as MATCHES
from match_analysis import score_totals
from match_store import load_match, save
from predict_challenged_kicks import GROUPS, TOUCHES, source
from review_loft_concessions import origin
from trace_native_concessions import scan


def goal_origins(job):
    path,ticks = job
    game = load_match(path)
    rows = game["decisions"]+[dict(state=game["final_state"])]
    assert len(ticks) == game["score"][1]
    return [dict(seed=game["seed"],tick=t,origin=origin(rows,t)) for t in ticks]


def main():
    root = MATCHES/"development"
    folder = root/"medium/usual"
    recent = json.loads((root/"usual-verified.json").read_text())
    assert len(recent) == 20
    paths = [folder/f"match-{r['seed']}.json" for r in recent if r["score"][1]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        games = list(pool.map(scan,[(p,root/"native/usual") for p in paths]))
    events = []
    for path, native in zip(paths,games):
        game = load_match(path)
        rows = game["decisions"] + [dict(state=game["final_state"])]
        for tick in native["conceded"]:
            start = origin(rows,tick)
            prior = [e for e in native["touches"] if start["tick"]-3 <= e["tick"] < tick]
            assert prior
            events.append(dict(seed=game["seed"],tick=tick,minute=min(90,1+int(tick*90/3000)),
                               origin=start, seconds_since_origin=round((tick-start["tick"])/10,1),
                               final_touch=prior[-1],touches=prior))
    assert len(events) == sum(r["score"][1] for r in recent)
    cohorts = {}
    all_scores = {r["seed"]:r["score"] for r in recent}
    origin_jobs = [(path,g["conceded"]) for path,g in zip(paths,games)]
    for stage in GROUPS:
        p = source(stage)
        for file in ("features.json","tactics.txt","sampler-checkpoint.txt"):
            assert (p/file).read_bytes() == (folder/file).read_bytes()
        native_games = [json.loads(f.read_text()) for f in sorted((TOUCHES/stage).glob("match-*.json"))]
        assert len(native_games) == 20
        assert not set(all_scores).intersection(g["seed"] for g in native_games)
        all_scores.update({g["seed"]:g["score"] for g in native_games})
        cohorts[stage] = score_totals([g["score"] for g in native_games])
        origin_jobs.extend((p/f"match-{g['seed']}.json",g["conceded"]) for g in native_games if g["conceded"])
    assert len(all_scores) == 140
    with ProcessPoolExecutor(max_workers=3) as pool:
        all_origins = [e for match in pool.map(goal_origins,origin_jobs) for e in match]
    assert len(all_origins) == sum(s[1] for s in all_scores.values())
    report = dict(recent=score_totals([r["score"] for r in recent]), previous=cohorts,
                  pooled=score_totals(list(all_scores.values())), recent_goals=events,
                  pooled_origins=Counter(e["origin"]["kind"] for e in all_origins), all_origins=all_origins,
                  origin_definition="Trace back to our last observed possession or the last restart; ignore keeper deflections close to the goal line without user control. This is where the scoring attack started and is not proof that our decision caused the goal.",
                  recent_origins=Counter(e["origin"]["kind"] for e in events))
    save(root/"clean-win-audit.json",report)
    print(report["recent"],report["pooled"],report["recent_origins"])
    for e in events:
        print(e["seed"],e["minute"],e["origin"],e["seconds_since_origin"],e["final_touch"])


if __name__ == "__main__":
    main()
