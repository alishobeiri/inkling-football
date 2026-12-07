"""Measure time with an intact clean sheet and identify offside-origin restarts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from compare_box_receiver_handoffs import OUT as BOX, source_paths
from compare_regain_first_headings import OUT as CHAMPION
from compare_space_before_pass import OUT
from match_store import load_match, save
from review_loft_concessions import origin
from test_repeated_sprint_in_matches import OUT as SPRINT


def measure(path):
    g = load_match(path)
    rows = [*g["decisions"], {"state":g["final_state"]}]
    time = Counter()
    first = Counter()
    restarts = []
    for t, (a,b) in enumerate(zip(rows, rows[1:])):
        s, after = a["state"], b["state"]
        gf, ga = s["score"]
        label = "leading" if gf > ga else "level"
        if ga == 0:
            time[label] += 1
            if after["score"][1] > 0:
                first[label] += 1
        if after["score"][1] > ga:
            event = origin(rows, t+1)
            mode = event["kind"]
            if mode in ("free_kick", "penalty"):
                start = event["tick"]
                while start > 0 and rows[start-1]["state"]["mode"] == mode:
                    start -= 1
                restarts.append(dict(mode=mode, start=start, last=event["tick"], goal=t+1))
    if restarts:
        from attribute_native_offside_touches import replay_touches
        lines = replay_touches(path, g, {r["start"] for r in restarts}, True)
        whistles = [list(map(int,l.split()[1:])) for l in lines if l.startswith("W ")]
        touches = [list(map(int,l.split()[1:])) for l in lines if l.startswith("T ")]
        for event in restarts:
            # The stoppage first appears in the sampled observation after the referee decision.
            start, last = event["start"], event["last"]
            prev = max((r for r in whistles if r[0] < start), default=None)
            event["last_offside"] = prev[:4] if prev else None
            kicks = [r for r in touches if last-2 <= r[0] <= last+4 and r[4] in (4,5,6,8) and r[5] == 0]
            event["restart_contact"] = kicks[0] if kicks else None
    return dict(seed=g["seed"], exposure_ticks=dict(time), first=dict(first), restarts=restarts)


def main():
    dirs = [Path(json.loads((CHAMPION/"qualification.json").read_text())["path"]),
            BOX/"forecast-and-deliberate/development/usual", BOX/"forecast-and-deliberate/confirmation/usual",
            SPRINT/"development/usual"]
    paths = source_paths() + [p for folder in dirs for p in sorted(folder.glob("match-*.json"))]
    assert len({p.name for p in paths}) == len(paths) == 120
    with ProcessPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(measure,paths))
    ticks = sum((Counter(r["exposure_ticks"]) for r in records),Counter())
    first = sum((Counter(r["first"]) for r in records),Counter())
    totals = {k:dict(first_concessions=first[k],ticks=ticks[k],
        per_full_match_equivalent=round(3001*first[k]/ticks[k],3)) for k in ticks}
    report = dict(matches=len(paths), totals=totals, restarts=[dict(seed=r["seed"],**s)
        for r in records for s in r["restarts"]], exposure="All simulation ticks from kickoff until the first goal conceded or the final whistle, including restarts.")
    save(OUT/"baseline-exposure.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
