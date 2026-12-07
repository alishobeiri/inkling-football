"""Test whether naming the incumbent button changes Inkling's judgment of identical alternatives."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from box_entry_footwork_context import SYSTEM, menu
from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache
from hard_evals import CACHE,check,signature
from match_store import save
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE
from train_box_entry_footwork import BASE,counts,examples,wait_for


OUT=NATIVE/"unnamed-incumbent-action"


def unmarked(row):
    line="Previous policy chose "+row["usual"]+". "
    check(row["text"].count(line)==1,"Different footwork prompt")
    return row["text"].replace(line,"")


def main():
    OUT.mkdir(exist_ok=True)
    groups=fixtures()
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),context=signature(Path(menu.__code__.co_filename)),
        sampler=signature(BASE/"sampler-checkpoint.txt"),method="Compare hosted initial weights with and without "
        "the one sentence naming the incumbent's planned button. Keep the geometry, legal labels and descriptions "
        "identical. Test 20 tuning matches first. Advance to 40 public and 60 separate fixtures only if the neutral "
        "wording strictly improves concessions or secure regains while preserving both versus named and incumbent "
        "inputs, and preserves goals for and opposing penalties."))
    cache=DecisionCache(CACHE,SYSTEM,(BASE/"sampler-checkpoint.txt").read_text().strip())
    try:
        for group in ("tune","public","archived"):
            wait_for(group,groups[group])
            rows=examples(group,groups[group])
            def choose(r):
                return cache.choose(r["text"]),cache.choose(unmarked(r))
            with ThreadPoolExecutor(3) as pool:
                pairs=list(pool.map(choose,rows))
            named,neutral=zip(*pairs)
            report=dict(incumbent=counts(rows,[r["usual"] for r in rows]),named=counts(rows,named),neutral=counts(rows,neutral))
            z=report["neutral"]
            def qualifies(a):
                return (z["ga"]<=a["ga"] and z["regains"]>=a["regains"] and z["gf"]>=a["gf"] and
                        z["penalties"]<=a["penalties"] and (z["ga"]<a["ga"] or z["regains"]>a["regains"]))
            changes=sum(a!=b for a,b in pairs)
            passed=changes>=3 and qualifies(report["incumbent"]) and qualifies(report["named"])
            save(OUT/(group+"-choices.json"),[dict(seed=r["seed"],tick=r["tick"],named=a,neutral=b)
                for r,(a,b) in zip(rows,pairs,strict=True)])
            save(OUT/(group+"-result.json"),dict(results=report,changed_from_named=changes,passed=passed))
            print(group,report,changes,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(advance=False,stopped_at=group))
                return
        save(OUT/"decision.json",dict(advance=True))
    finally:
        cache.db.close()


if __name__=="__main__":
    main()
