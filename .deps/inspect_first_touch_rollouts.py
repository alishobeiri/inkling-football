"""Compare the fitted action's historical goal rescues with its unselected alternatives."""
from collections import Counter
import json
from pathlib import Path

from audit_first_hard_concessions import folders, OUT
from hard_first_touch import best, choice, LABELS
from match_store import load_match, save
from probe_hard_first_touch import DEST
from sampling_protocol import displayed_keys


def summarize(group, cfg):
    cases=json.loads((OUT/f"{group}-known-first-touch.json").read_text())["cases"]
    counts=Counter(total=len(cases))
    for case in cases:
        possible=False
        offered=False
        rescue=False
        for window in case["windows"]:
            opts=window["options"]
            assert window["arms"][opts["usual"]][1]>0
            possible |= any(v[1]==0 for v in window["arms"].values())
            if window["phase"] in cfg["phases"]:
                name=best(dict(phase=window["phase"],opts=opts,x=window["x"]),cfg)
                if name:
                    offered=True
                    rescue |= window["arms"][opts[name]][1]==0
        counts.update(reachable=bool(case["windows"]),any_action_prevented=possible,
                      fitted_menu=offered,fitted_action_prevented=rescue)
    return counts


def verify_menu(cfg):
    for folder in folders()["recent"]:
        for path in sorted(folder.glob("match-*.json")):
            game=load_match(path)
            rows=game["decisions"]
            for i,row in enumerate(rows):
                if row.get("target_comparison"):
                    continue
                result=choice(rows,i,row["reply"],cfg)
                if result:
                    text,tag=result
                    keys=displayed_keys(text,LABELS)
                    assert set(keys)=={row["reply"],tag["move"]}
                    return dict(seed=game["seed"],tick=i,text=text,options=keys)
    raise RuntimeError("No legal first-touch menu in the historical check set")


if __name__=="__main__":
    cfg=json.loads((DEST/"policy.json").read_text())
    report={g:summarize(g,cfg) for g in ("earlier","recent")}
    report["sample_menu"]=verify_menu(cfg)
    save(OUT/"known-goal-coverage.json",report)
    print(json.dumps(report,indent=2))
