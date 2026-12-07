"""Replay return passes that actually reached their named receiver and test the next decision."""
from collections import Counter
import json
from pathlib import Path
import sys

from probe_possession_choices import CACHE, OUT, ROOT, collect, run_engine
from evaluate_inkling import DecisionCache
from match_store import save


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    dest=OUT/"first-touch"
    dest.mkdir(exist_ok=True)
    design=json.loads((OUT/"design.json").read_text())
    save(dest/"design.json",dict(positions=design["fixtures"],method="Only return passes actually received by their named target in the original branching experiment. Replay their entire lead-up with the same native buttons and hosted checkpoint. On the first receipt alone compare ordinary play with releasing held sprint, or with one movement toward a four-metre lane that widens separation from a marker initially within seven metres. Inkling resumes immediately. Require fewer possession losses, no fewer goals scored and no more goals conceded on development and reserve separately."))
    cache=DecisionCache(CACHE,"",(OUT/"sampler-checkpoint.txt").read_text().strip())
    try:
        for phase,files in design["fixtures"].items():
            paths=[Path(p) for p in files]
            rows=collect(paths,phase,cache,dest,__file__)
            summary={}
            for mode in ("back","settle","move"):
                c=Counter()
                for r in rows:
                    o=r["outcomes"][mode]
                    c.update(n=1,first_touch_command=any(t==o["received"] for t,k in o["issued"]),
                             lost=o["lost"] is not None,gf=o["gf"],ga=o["ga"])
                summary[mode]=c
            save(dest/(phase+".json"),summary)
            print(phase,summary,flush=True)
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:run_engine(Path(sys.argv[2]),sys.argv[3],review_receipt=True)
    else:main()
