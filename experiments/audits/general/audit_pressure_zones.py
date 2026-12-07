"""Locate the identical post-switch states in the completed paired Pressure experiment."""
from collections import defaultdict
import json
from pathlib import Path

from match_store import load_match, save
from test_switch_pressure import metrics, recoveries
from verify_switch_pressure import OUT


def audit(base, press, fixtures):
    rows=[]
    for seed in fixtures:
        games=[load_match(d/f"match-{seed}.json") for d in (base,press)]
        events=[{(r["frame"],r["state_hash"]):r for r in recoveries(g,m)}
                for g,m in zip(games,("switch_only","pressure"))]
        for identity in events[0].keys() & events[1].keys():
            i=identity[0]
            s=games[0]["decisions"][i]["state"]
            assert s==games[1]["decisions"][i]["state"]
            depth=(1+s["ball"][0])*54.4
            zone="defensive third" if depth<108.8/3 else "middle third" if depth<2*108.8/3 else "attacking third"
            rows.append(dict(seed=seed,frame=i,depth=depth,zone=zone,role=s["ours_roles"][s["active"]],
                             switch_only=events[0][identity],pressure=events[1][identity]))
    return rows


def main():
    seeds=json.loads((OUT/"comparison.json").read_text())["seeds"]
    fresh=Path(json.loads((OUT/"fresh-medium.json").read_text())["folder"])
    tail=json.loads((fresh/"frozen.json").read_text())["seeds"]
    assert not set(seeds)&set(tail)
    rows=audit(OUT/"switch_only",OUT/"pressure",seeds)+audit(fresh/"paired-switch-only",fresh,tail)
    groups=defaultdict(list)
    for r in rows:
        groups[r["zone"]].append(r)
    result={zone:{m:metrics([r[m] for r in subset]) for m in ("switch_only","pressure")} for zone,subset in groups.items()}
    save(OUT/"pitch-thirds.json",dict(matches=len(seeds)+len(tail),switches=len(rows),groups=result,events=rows))
    print({z:[v["switch_only"]["switches"],v["switch_only"]["mean_seconds_capped_10"],
              v["pressure"]["mean_seconds_capped_10"]] for z,v in result.items()},flush=True)


if __name__=="__main__":
    main()
