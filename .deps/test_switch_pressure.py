"""Run switch-only and switch-then-Pressure on the same frozen trigger and medium fixtures."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from statistics import mean, median

from match_analysis import score_totals
from match_store import load_match, save
from switch_followup import transferred
from test_restart_flight import fixtures
from verify_switch_pressure import CONFIRM, OUT, PARENT


def recoveries(game, mode):
    rows = game["decisions"]
    states = [r["state"] for r in rows] + [game["final_state"]]
    events = []
    for i, row in enumerate(rows):
        applies = transferred(rows, i)
        assert (row["reply"] == "c") == (mode == "pressure" and applies)
        if not applies:
            continue
        s = states[i]
        after = states[i+1]
        assert "pressure" not in s["sticky"]
        if mode == "pressure":
            assert row["action"] == "pressure"
            # A reset can clear native sticky state before a release is needed.
            if after["score"] == s["score"] and after["mode"] == "normal":
                assert "pressure" in after["sticky"]
            if "pressure" in after["sticky"] and i+1 < len(rows):
                assert rows[i+1]["action"] == "release_pressure" and "pressure" not in states[i+2]["sticky"]
        else:
            assert "pressure" not in after["sticky"]
        delay, end = None, "window"
        for t in range(i+1,min(i+101,len(states))):
            z = states[t]
            if z["score"] != s["score"] or z["mode"] != "normal":
                end = "stoppage"
                break
            if z["possession"][0] == 0:
                delay, end = t-i, "regained"
                break
        else:
            if len(states)-1-i < 100:
                end = "full time"
        events.append(dict(seed=game["seed"],frame=row["frame"],old=states[i-1]["active"],new=s["active"],
                           state_hash=sha256(json.dumps(s,sort_keys=True).encode()).hexdigest(),
                           action=row["action"],regain_ticks=delay,end=end))
    return events


def metrics(events):
    hits = [v["regain_ticks"]/10 for v in events if v["regain_ticks"] is not None]
    complete = [v for v in events if v["end"] != "full time"]
    return dict(switches=len(events),regains_3s=sum(x<=3 for x in hits),regains_10s=len(hits),
                median_seconds_when_regained=median(hits) if hits else None,
                cases_for_capped_mean=len(complete),
                mean_seconds_capped_10=mean((v["regain_ticks"] or 100)/10 for v in complete) if complete else None)


def main():
    pilot = json.loads((OUT/"native-pilot.json").read_text())
    assert pilot["pressure_after"] and pilot["released"] and not pilot["pressure_in_control"]
    for f in ("features.json","tactics.txt","player.txt","sampler-checkpoint.txt"):
        assert (PARENT/f).read_bytes() == (CONFIRM/f).read_bytes()
    files = [*sorted(PARENT.glob("match-*.json")),*sorted(CONFIRM.glob("match-*.json"))]
    archived = {int(p.stem.split("-")[-1]):p for p in files}
    assert len(archived) == len(files) == 60
    seeds = list(archived)
    save(OUT/"design.json",dict(seeds=seeds,baseline=str(PARENT),second_group=str(CONFIRM),
         trigger="Frozen reachable-defender switch. Preserve the exact checkpoint, code, trigger prompt and thresholds.",
         intervention="After w visibly transfers control to an outfielder in open play without a regain, give c as "
                      "that shirt's first button and release on the next decision if held. Both use identical native action sets.",
         outcomes="Count clean wins and total goals for/against on all fixtures. Time from handoff to first observed "
                  "own possession before a stoppage within ten seconds, giving unsuccessful windows ten seconds in "
                  "the capped mean. Report the median among regains, and identical-start pairs separately."))
    base = json.loads((PARENT/"features.json").read_text())
    def run(mode):
        cfg = dict(base,switch_followup=mode)
        scores, events, all_switches = [], [], 0
        for game in fixtures(OUT/mode, cfg, seeds):
            rows = game["decisions"]
            if mode == "switch_only":
                reference = load_match(archived[game["seed"]])
                assert reference["decisions"] == rows and reference["final_state"] == game["final_state"]
            scores.append(game["score"])
            events.extend(recoveries(game,mode))
            all_switches += sum(r["reply"]=="w" for r in rows)
        return dict(score=score_totals(scores),scores=scores,regains=metrics(events),events=events,
                    switch_requests=all_switches)
    modes = ("switch_only","pressure")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {m:pool.submit(run,m) for m in modes}
        result = {m:j.result() for m,j in jobs.items()}
    def key(e):
        return e["seed"], e["frame"], e["state_hash"]
    both = set.intersection(*[{key(e) for e in result[m]["events"]} for m in modes])
    paired = {m:metrics([e for e in result[m]["events"] if key(e) in both]) for m in modes}
    for seed in seeds:
        a = load_match(OUT/"switch_only"/f"match-{seed}.json")
        b = load_match(OUT/"pressure"/f"match-{seed}.json")
        first = next((i for i,(r,s) in enumerate(zip(a["decisions"],b["decisions"],strict=True)) if r!=s),None)
        if first is not None:
            assert a["decisions"][first]["state"] == b["decisions"][first]["state"]
            assert transferred(b["decisions"],first) and b["decisions"][first]["action"] == "pressure"
    result["identical_handoffs"] = paired
    result["matches_with_identical_openings"] = len({seed for seed,_,_ in both})
    result["seeds"] = seeds
    save(OUT/"comparison.json",result)
    print({m:(v["score"],v["regains"],v["switch_requests"]) for m,v in result.items() if m in modes},flush=True)
    print("identical handoffs",paired,flush=True)


if __name__ == "__main__":
    main()
