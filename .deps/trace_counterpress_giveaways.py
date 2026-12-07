"""Read the physical touches behind own-half losses that preceded goals in the full matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import sys

from audit_medium_turnover_contacts import extract
from fit_counterattack_actions import OUT
from match_store import save


if __name__=="__main__":
    name,stage=sys.argv[1:]
    report={}
    for mode in ("usual",name):
        root=OUT/name/stage/mode
        dest=root/"native-giveaways";dest.mkdir(exist_ok=True)
        files=sorted(root.glob("match-*.json"))
        assert len(files)==20
        with ProcessPoolExecutor(max_workers=2) as pool:
            records=[e for batch in pool.map(partial(extract,contact_folder=dest),files) for e in batch]
        report[mode]=dict(total=len(records),contacts=Counter(r["outcome"] for r in records),cases=records)
    save(OUT/name/(stage+"-giveaway-contacts.json"),report)
    print({m:r["contacts"] for m,r in report.items()},flush=True)
