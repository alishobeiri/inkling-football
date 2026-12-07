"""Audit the first native button and the recovery time after exactly matched defender switches."""
import json
import sys

from compare_hard_archives import OUT as ARCHIVE
from isolate_hard_pressure import OUT, CONFIRM, SEEDS
from match_store import load_match, save
from test_switch_pressure import metrics, recoveries


def main(stage):
    fixtures=SEEDS["development"] if stage=="development" else CONFIRM
    ordinary_root=ARCHIVE if stage=="development" else OUT
    report={}
    for level,seeds in fixtures.items():
        all_events={"switch_only":[],"pressure":[]}
        for seed in seeds:
            for mode,folder in (("switch_only",ordinary_root/stage/level/"usual"),("pressure",OUT/stage/level/"passing_pressure")):
                g=load_match(folder/f"match-{seed}.json")
                assert g["finished"] and g["seed"]==seed and len(g["decisions"])==g["frames"]==3001
                all_events[mode].extend(recoveries(g,mode))
        by_mode={m:{(e["seed"],e["frame"],e["state_hash"]):e for e in es} for m,es in all_events.items()}
        common=set(by_mode["pressure"]) & set(by_mode["switch_only"])
        group={}
        for m,events in all_events.items():
            matched=[by_mode[m][k] for k in sorted(common)]
            group[m]=dict(all=metrics(events),matched=metrics(matched),matched_events=matched)
        report[level]=group
        print(level,{m:v["matched"] for m,v in group.items()},flush=True)
    save(OUT/(stage+"-regains.json"),report)


if __name__=="__main__":
    main(sys.argv[1])
