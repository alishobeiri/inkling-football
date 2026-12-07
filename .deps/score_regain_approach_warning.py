"""Check whether the existing live approach cue fires in time to affect a scoreless regain."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from first_time_regain_outlet import approach
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save


PARENT = TRIALS/"defender-trailing-ball-v1/regain-sequences/current"


def fixture(record):
    path = Path(record["trace"])
    check(signature(path)==record["trace_sha256"],"Different regain trace")
    game = verified_game(path.parent,record["seed"])
    rows = game["decisions"]
    events = {e["tick"]:e for e in record["regains"] if e["phase"]=="scoreless"}
    alerts = []
    covered = set()
    for tick,row in enumerate(rows[:-83]):
        if row["state"]["score"] != [0,0]:
            break
        if alerts and tick-alerts[-1]["tick"]<5:
            continue
        signal = approach(rows,tick)
        if signal is None:
            continue
        # A new controlled shirt or a restart breaks the forecast for this player.
        target = None
        for j in range(tick+1,tick+5):
            z = rows[j]["state"]
            if z["score"]!=[0,0] or z["mode"]!="normal" or z["active"]!=row["state"]["active"]:
                break
            if j in events:
                target = j
                covered.add(j)
                break
            if z["possession"][0]==0:
                break
        alerts.append(dict(tick=tick,regain=target))
    # Match the full four-tick forecasting window and the full outcome horizon.
    eligible = {t for t in events if 4<=t<=len(rows)-83}
    immediate = {t for t in eligible if events[t]["lost"]==t+1}
    return dict(seed=game["seed"], alerts=alerts, eligible=sorted(eligible),
                covered=sorted(covered & eligible), immediate=sorted(immediate), immediate_covered=sorted(covered & immediate))


def main():
    dest = PARENT/"approach-warning"
    dest.mkdir(exist_ok=True)
    report = {}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            result = list(pool.map(fixture,read(PARENT/(group+".json"))))
            alerts = [a for r in result for a in r["alerts"]]
            totals = {key:sum(len(r[key]) for r in result) for key in ("eligible","covered","immediate","immediate_covered")}
            report[group] = dict(alerts=len(alerts),hits=sum(a["regain"] is not None for a in alerts),**totals)
            save(dest/(group+".json"),result)
            print(group,report[group],flush=True)
    save(dest/"results.json",dict(sets=report, detector=signature(Path(approach.__code__.co_filename)),
                                  evaluator=signature(Path(__file__))))


if __name__ == "__main__":
    main()
