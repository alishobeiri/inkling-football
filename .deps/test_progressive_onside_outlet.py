"""Test progressive onside outlets on medium seeds with the incumbent policy."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from compare_leading_offsides import OUT as PARENT
from evaluate_inkling import DecisionCache
from match_store import load_match, save
from probe_moving_short_target import engine
from progressive_onside_outlet import SYSTEM, offer, follow
from trace_native_concessions import source

OUT = PARENT / "progressive-onside-outlet"


def scan(path):
    game = load_match(path)
    rows = game["decisions"]
    events = []
    for i, row in enumerate(rows):
        event = offer(rows, i, row["reply"])
        if event:
            events.append(dict(seed=game["seed"], tick=i, **event))
    return events


def paths(stage):
    if stage.startswith("archive_"):
        from probe_moving_short_target import paths as archive
        return archive(stage)
    return sorted(source(stage).glob("match-*.json"))


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT / "design.json", dict(method="Only when the current player chooses a long ground pass toward a runner beyond or crossing the line, compare that pass with an onside ground outlet that itself gains at least two metres. Prefer an already aligned outlet when viable. If Inkling turns, offer the pass for three ticks while this same lane stays open. Include successful original attacks, every observable opportunity and normal hosted play after the choice. Compare first offside, completed passes, time retaining the ball and goals over 13 simulated seconds or to the first goal. Compare two disjoint medium cohorts. For further full games require fewer pooled offsides, no fall in pooled completions, possession or goals for and no extra concessions in either half."))
    dest = OUT / (stage + "-positions.json")
    if not dest.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:
            events = [event for group in pool.map(scan, paths(stage)) for event in group]
        save(dest, events)
    return json.loads(dest.read_text())


def first(rows, i, key, event, ask):
    observed = offer(rows, i, key)
    assert observed and all(event[k] == v for k, v in observed.items())
    return ask(SYSTEM, observed["text"])


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    events = plan(stage)
    seeds = {e["seed"] for e in events}
    files = [p for p in paths(stage) if int(p.stem[6:]) in seeds]
    rows = []
    if files:
        checkpoint = (files[0].parent / "sampler-checkpoint.txt").read_text().strip()
        assert all((p.parent / "sampler-checkpoint.txt").read_text().strip() == checkpoint for p in files)
        cache = DecisionCache(CACHE, "", checkpoint)
        try:
            rows = collect(files, stage, cache, OUT, __file__)
        finally:
            cache.db.close()
    assert len(rows) == len(events)
    result = {}
    for variant in ("usual", "outlet"):
        stats = Counter()
        for r in rows:
            v = r["outcomes"][variant]
            stats[v["first"][0]] += 1
            stats["changed"] += v["buttons"][0] != "l"
            stats["intended_receiver"] += v["first"][0] == "completed" and v["first"][2] == r["event"]["outlet"]["shirt"]
            for k in ("gf", "ga", "owned_ticks"):
                stats[k] += v[k]
        result[variant] = stats
    save(OUT / (stage + ".json"), dict(positions=len(rows), counts=result, events=rows))
    print(stage, len(rows), result, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--engine":
        engine(Path(sys.argv[2]), sys.argv[3], opening=first, follow=follow, output=OUT, variant="outlet")
    elif sys.argv[1] == "scan":
        for stage in sys.argv[2:]:
            print(stage, len(plan(stage)), flush=True)
    else:
        run(sys.argv[1])
