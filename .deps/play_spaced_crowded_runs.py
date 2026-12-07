"""Test one defensive review per 30 seconds, matching the interval used for action returns."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import sys

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import LEDGER
from match_store import save
from play_compared_runs import OUT as PARENT, STARTS as SOURCE_STARTS
from play_crowded_warning import read,run_arm,assess
from qualify_inkling import file_hash

OUT=PARENT.parent/"spaced-matches"
STARTS={"screen":SOURCE_STARTS["screen"],"repeat":19665}


def freeze():
    OUT.mkdir(exist_ok=True)
    base=LEDGER/read(PARENT/"design.json")["incumbent"]
    dest=OUT/"player";dest.mkdir(exist_ok=True)
    src=PARENT/"player";fs=read(src/"features.json")
    fs["lead_contact"]["crowded_warning"]["minimum_warning_gap"]=300
    frozen_json(dest/"features.json",fs)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/n).exists():shutil.copyfile(src/n,dest/n)
        assert file_hash(dest/n)==file_hash(base/n)
    frozen_json(OUT/"design.json",dict(incumbent=str(base.relative_to(LEDGER)),seeds={k:list(range(v,v+40)) for k,v in STARTS.items()},
        method="The successful 30-second branches each gave one new instruction. If the frequent version misses its full-match promotion criteria, test identical wording with at least 300 simulation ticks between offers. Reuse its original full-match controls. Require no fewer wins or clean wins, no more goals conceded, at least 95% of goals scored, and a strict improvement. Confirm a passing result on forty new fixtures."))
    return base,dest


def main():
    base,dest=freeze()
    prior=read(PARENT/"decision.json")
    if prior["promoted"]:return
    run_arm("screen","warning",dest,OUT,STARTS)
    screen=assess("screen",OUT,STARTS,PARENT)
    repeat=None
    if screen["passed"]:
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(run_arm,"repeat",a,p,OUT,STARTS) for a,p in (("current",base),("warning",dest))]
            for j in jobs:j.result()
        repeat=assess("repeat",OUT,STARTS)
    promote=bool(repeat and repeat["passed"]);ledger=read(LEDGER/"selection.json")
    assert LEDGER/ledger["player"] in (base,dest)
    report=dict(screen=screen["totals"],repeat=repeat["totals"] if repeat else None,promoted=promote,
                choices=screen["choices"],changed_matches=screen["changed_matches"])
    frozen_json(OUT/"decision.json",report)
    if promote:
        ledger.update(player=str(dest.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
            selected="Compare defensive paths at 30-second intervals",feature_sha256=file_hash(dest/"features.json"),
            reason="Improved full hard-match results on two independent forty-fixture comparisons.",paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger["latest_assessment"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger);print(json.dumps(report),flush=True)


if __name__=="__main__":
    if "--design" in sys.argv:freeze()
    else:main()
