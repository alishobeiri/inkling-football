"""Render the actual buildup to every concession of the lead-aware medium qualification."""
from collections import Counter
from pathlib import Path
import json,time
from compare_leading_offsides import OUT
from match_store import save
from render_conceded_reels import main
from review_loft_concessions import collect
if __name__=="__main__":
    receipt=OUT/"official-medium-review.json"
    while not receipt.exists():time.sleep(2)
    audit=json.loads(receipt.read_text());folder=Path(audit["folder"])
    flags={(e["seed"],e["tick"]):e["direct_from_offside"] for match in audit["matches"] for e in match["concessions"]}
    cases=collect(folder)
    assert len(cases)==len(flags)==audit["summary"]["conceded"]
    for c in cases:c["offside_restart"]=flags[c["seed"],c["tick"]]
    report=dict(summary=dict(matches=audit["summary"]["matches"],conceded=len(cases),origins=Counter(c["origin"]["kind"] for c in cases)),cases=cases)
    dest=folder/"concession-review";dest.mkdir(exist_ok=True)
    save(dest/"build-up.json",report)
    main("all-conceded",report,("Medium qualification",folder),dest)
