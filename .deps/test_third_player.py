"""Compare two ways of playing through a third teammate under pressure in our own half."""
from collections import Counter
from pathlib import Path
import sys

from audit_receive_outlet import OUT as PROJECT
from branch_box_approach import CACHE,PARENT,ROOT,groups
from branch_return_run import collect,engine
from evaluate_inkling import DecisionCache
from match_store import save

OUT=PROJECT/"replays"


def totals(rows,mode):
    c=Counter(cases=len(rows))
    for r in rows:
        v=r["outcomes"][mode]
        c.update(gf=v["gf"],ga=v["ga"],to_target=v["first"]=="third player",
                 completed=v["first"] in ("third player","other teammate"),lost=v["first"]=="intercepted")
    return c


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    split=groups()
    save(OUT/"design.json",dict(groups={g:[p.name for p in paths] for g,paths in split.items()},method=
         "At an actual first touch from a teammate in our own half, with a rival within 4.5 metres, compare "
         "ordinary play to two ways of passing to an open third shirt. Aim and play promptly, or take the ball "
         "away for 0.3 seconds then aim and play. Recheck the lane and onside position before passing. "
         "Resume the frozen player after the kick. Require more completions, more passes to the target, fewer "
         "interceptions and a goal improvement without worsening either goal total. Confirm on sixty separate fixtures."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    modes=["aim_then_kick","touch_then_kick"]
    try:
        for group,paths in split.items():
            rows=collect(paths,group,cache,OUT,__file__)
            results={m:totals(rows,m) for m in ["usual",*modes]}
            print(group,results,flush=True)
            save(OUT/(group+".json"),results)
            b=results["usual"]
            eligible=[m for m in modes if (a:=results[m])["completed"]>b["completed"]
                      and a["lost"]<b["lost"] and a["to_target"]>b["to_target"]
                      and a["gf"]>=b["gf"] and a["ga"]<=b["ga"] and (a["gf"]>b["gf"] or a["ga"]<b["ga"])]
            if not eligible:
                save(OUT/"decision.json",dict(stopped=group))
                return
            best=max(eligible,key=lambda m:(-results[m]["ga"],results[m]["gf"],results[m]["completed"]))
            modes=[best]
        save(OUT/"decision.json",dict(advance=True,mode=best))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],third=True)
    else:
        main()
