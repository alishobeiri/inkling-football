"""Test the dribble button for a short first touch at pressured own-half receptions."""
from collections import Counter
from pathlib import Path
import sys

from branch_box_approach import CACHE,PARENT,ROOT,groups
from branch_return_run import PASS,collect,engine
from evaluate_inkling import DecisionCache
from match_store import save

OUT=PASS.parent/"third-player-outlet/close-control"


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    sets=groups()
    save(OUT/"design.json",dict(sets={k:[p.name for p in ps] for k,ps in sets.items()},
         method="On receiving a teammate's pass under pressure in our own half, compare a normal first touch "
         "with releasing sprint when necessary and enabling dribble for 0.3 seconds, on either the carried "
         "heading or a turn away from the nearest marker. Release the added dribble after the touch or a "
         "turnover. The model resumes its established play. Require fewer first losses, no regression in "
         "either 12-second goal total, and improvement in at least one goal total. Select once in 100 games "
         "and apply the same rule on 60 separate fixtures."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    modes=["close_control","close_control_turn"]
    try:
        for stage,paths in sets.items():
            data=collect(paths,stage,cache,OUT,__file__)
            total={}
            for m in ["usual",*modes]:
                c=Counter(cases=len(data))
                for case in data:
                    r=case["outcomes"][m]
                    c.update(gf=r["gf"],ga=r["ga"],lost=r["first"]=="intercepted",
                             teammate=r["first"] in ("third player","other teammate"))
                total[m]=c
            save(OUT/(stage+".json"),total)
            print(stage,total,flush=True)
            b=total["usual"]
            valid=[m for m in modes if (v:=total[m])["lost"]<b["lost"] and v["ga"]<=b["ga"]
                   and v["gf"]>=b["gf"] and (v["ga"]<b["ga"] or v["gf"]>b["gf"])]
            if not valid:
                save(OUT/"decision.json",dict(stopped=stage))
                return
            modes=[max(valid,key=lambda m:(-total[m]["ga"],total[m]["gf"],-total[m]["lost"]))]
        save(OUT/"decision.json",dict(advance=True,mode=modes[0]))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],third=True,protect=True)
    else:
        main()
