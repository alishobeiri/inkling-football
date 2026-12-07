"""Render every concession from the frozen offside-aware qualification and retain its native buildup."""
from collections import Counter
import json
from compare_dribble_pursuit import ROOT
from compare_completed_review import OUT
from match_store import save
from render_conceded_reels import main
from review_loft_concessions import collect
if __name__=="__main__":
    source=ROOT/json.loads((OUT/"official-medium.json").read_text())["folder"]
    audit=json.loads((OUT/"official-offside-goals.json").read_text())
    cases=collect(source)
    by_goal={(r["seed"],r["tick"]+1):r for r in audit["goals"]}
    assert len(cases)==audit["conceded"]==len(by_goal)
    for r in cases:r["offside_restart"]=by_goal[r["seed"],r["tick"]]["direct_from_offside"]
    report=dict(summary=dict(matches=audit["fixtures"],conceded=len(cases),origins=Counter(r["origin"]["kind"] for r in cases)),cases=cases)
    dest=source/"concession-review";dest.mkdir(exist_ok=True)
    save(dest/"build-up.json",report)
    main("all-conceded",report,("Medium qualification",source),dest)
