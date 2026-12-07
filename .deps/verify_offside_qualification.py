from concurrent.futures import ProcessPoolExecutor
import json
from compare_completed_review import OUT
from verify_pass_review_matches import ROOT,check
from match_store import save
if __name__=="__main__":
    p=ROOT/json.loads((OUT/"official-medium.json").read_text())["folder"]
    with ProcessPoolExecutor(max_workers=3) as pool:records=list(pool.map(check,sorted(p.glob("match-*.json"))))
    assert len(records)==20
    save(OUT/"verified-official-medium.json",records)
    print(len(records),sum(r["verified_decisions"] for r in records))
