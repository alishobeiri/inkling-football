"""Check if a close defender benefits from committing to the line for another 0.1 or 0.3 seconds."""
from collections import Counter
import json

from audit_running_balls import fixtures
from branch_box_approach import CACHE,PARENT,ROOT,cohort,groups
from evaluate_inkling import DecisionCache
from learn_carrier_turn import OUT as TURNS
from match_store import save


def count(rows,mode):
    counts=Counter(positions=len(rows))
    for r in rows:
        for label in ("ga","gf","original_attack_goal"):
            counts[label]+=r["outcomes"][mode][label]
        delay=r["outcomes"][mode]["regain"]
        counts["regains_3s"]+=delay is not None and delay<=30
    return counts


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    out=TURNS/"follow-through"
    triggers={e["seed"] for e in json.loads((out/"audit.json").read_text())["events"] if e["carrier_kept_heading"]}
    selection=[p for p in fixtures() if int(p.stem.split("-")[-1]) in triggers]
    validation=groups()["test"]
    save(out/"design.json",dict(method="Find the first turn of at least 90 degrees commanded within 0.6 seconds "
         "of a close-duel opening when the opposing carrier still moves within 30 degrees of their original heading. "
         "At the exact turn compare ordinary play with holding the first direction for one or three more ticks. "
         "End the hold earlier if the carrier, controlled shirt, play or heading changes. Continue the same hosted "
         "policy thereafter. Count goals in ten seconds. Require fewer conceded, no fewer goals scored and "
         "no more original attack goals on both archive and sixty separate fixtures. Only then consider changing the prompt.",
         eligible_selection=[p.name for p in selection],validation=[p.name for p in validation]))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    modes=["one_more","three_more"]
    try:
        for group,paths,minimum in (("selection",selection,12),("reserved",validation,5)):
            rows=cohort(paths,group,cache,follow=True)
            totals={m:count(rows,m) for m in ["usual",*modes]}
            print(group,totals,flush=True)
            save(out/(group+".json"),totals)
            b=totals["usual"]
            valid=[m for m in modes if len(rows)>=minimum and totals[m]["ga"]<b["ga"]
                   and totals[m]["gf"]>=b["gf"] and totals[m]["original_attack_goal"]<=b["original_attack_goal"]]
            if not valid:
                save(out/"decision.json",dict(stopped=group))
                return
            best=max(valid,key=lambda m:(-totals[m]["ga"],totals[m]["gf"],totals[m]["regains_3s"]))
            modes=[best]
        save(out/"decision.json",dict(advance=True,selected=best))
    finally:
        cache.db.close()


if __name__=="__main__":
    main()
