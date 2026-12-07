"""Compare braking on approach with maintaining sprint or trying close control after braking."""
import json,sys
from pathlib import Path
from probe_contested_outlet import BASE,OFFICIAL,OUT as PARENT,engine
from branch_return_run import collect
from compare_dribble_pursuit import ROOT,CACHE
from contact_speed import SYSTEM
from evaluate_inkling import DecisionCache
from match_store import save

OUT=PARENT/"speed";MODES=("usual","ease","turn","trap")
def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    if not (OUT/"design.json").exists():
        save(OUT/"design.json",dict(method="All 188 prior representative contest starts were sprinting. Native Dribble plus Sprint sets KnockOn. Compare releasing Sprint alone, steering after releasing Sprint, or using Dribble only after Sprint has released. Same snapshots and frozen genuine follow-up actions. Require no additional goals conceded and no fewer goals scored, with a defensive or recovery improvement. Confirm eligible modes independently before full matches."))
    cache=DecisionCache(CACHE,"",(OFFICIAL/"sampler-checkpoint.txt").read_text().strip())
    try:
        report={}
        for l in (("focal",) if stage=="focal" else ("medium","hard")):
            if stage=="focal":
                seeds={c["seed"] for c in json.loads((OFFICIAL/"concession-review/turnover-actions.json").read_text())}
                files=[OFFICIAL/f"match-{s}.json" for s in sorted(seeds)];group="focal"
            else:
                group=stage+"-"+l
                folder=BASE/("confirmation" if stage=="development" else "development")/l/"guard"
                files=sorted(folder.glob("match-*.json"))[:10 if l=="medium" else 12]
            records=collect(files,group,cache,OUT,__file__)
            report[l]={m:dict({k:sum(r["outcomes"][m][k] for r in records) for k in ("secured","own","exited","retained_ticks","ga","gf")},
                      n=len(records),release_sprint=sum(r["outcomes"][m]["first"]=="R" for r in records)) for m in MODES}
            print(group,report[l],flush=True)
        save(OUT/(stage+".json"),report)
    finally:cache.db.close()
if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3],modes=MODES,feature="contact_speed",system=SYSTEM,output=OUT)
    else:run(sys.argv[1])
