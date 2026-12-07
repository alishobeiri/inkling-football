"""Independently replicate the same scoreless passing policy on 40 more new seeds."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import time

from compare_clean_defenses import frozen_json
from match_analysis import score_totals
from match_store import save
from qualify_inkling import file_hash
from summarize_hard_defense_rl import compare
from test_scoreless_build_out import OUT as ORIGINAL, GROUPS as PREVIOUS, run, summarize
from test_receipt_outlet_matches import player

OUT=ORIGINAL/"replication"
GROUPS={"first":list(range(19105,19125)),"second":list(range(19125,19145))}


def read(path):
    return json.loads(path.read_text())


def main():
    OUT.mkdir(exist_ok=True)
    config=ORIGINAL/"player"
    files=("features.json","tactics.txt","sampler-checkpoint.txt")
    frozen_json(OUT/"design.json",dict(groups=GROUPS,source={n:file_hash(config/n) for n in files},
        baseline={n:file_hash(player("usual")/n) for n in files},
        method="Replicate the first fresh comparison only if it qualifies after native replay. Both players and "
        "all thresholds are frozen. Publish all 40 new full matches. To select the new player, require the "
        "replication to preserve or improve wins, clean wins, and goals conceded while preserving at least 95% "
        "of scoring. On 80 pooled pairs require more clean wins, fewer goals against and at least as many wins "
        "and goals scored. Report the 40 new games separately and estimate uncertainty by paired fixture."))
    deadline=time.monotonic()+600
    while not (ORIGINAL/"results.json").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Original full-match verification pending")
        time.sleep(3)
    assert read(ORIGINAL/"results.json")["passed"]
    jobs=[(g,m) for g in GROUPS for m in ("usual","build")]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(partial(run,root=OUT,cohorts=GROUPS,candidate=config),jobs))
    summarize(OUT,GROUPS)
    full={"usual":[],"trained":[]}
    for root,cohorts in ((ORIGINAL,PREVIOUS),(OUT,GROUPS)):
        for grp,seeds in cohorts.items():
            for arm in ("usual","build"):
                verified=read(root/grp/arm/"verified-decisions.json")
                assert {r["seed"] for r in verified}==set(seeds)
                stats=read(root/grp/arm/"summary.json")
                assert len(seeds)==len(stats["scores"])
                full["trained" if arm=="build" else "usual"].extend(stats["scores"])
    repeat=read(OUT/"results.json");old,new=repeat["usual"],repeat["build"]
    a,b=map(score_totals,(full["usual"],full["trained"]))
    passed=(new["wins"]>=old["wins"] and new["clean_wins"]>=old["clean_wins"]
            and new["goals_against"]<=old["goals_against"] and new["goals_for"]>=.95*old["goals_for"]
            and b["clean_wins"]>a["clean_wins"] and b["goals_against"]<a["goals_against"]
            and b["wins"]>=a["wins"] and b["goals_for"]>=a["goals_for"])
    result=dict(replicated_and_selected=passed,pooled={"usual":a,"build":b},paired=compare(full,"usual"),
                first_40=read(ORIGINAL/"results.json"),next_40=repeat)
    save(OUT/"decision.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("first_40","next_40")}),flush=True)


if __name__=="__main__":
    main()
