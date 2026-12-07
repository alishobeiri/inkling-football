"""Freeze and collect previously unused pitch states for validating the ground-lane safeguard."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from audit_final_receptions import OUT as DEFENSE
from check_kick_release_aim import OUT,cases
from kick_release_aim import forward_support
from release_lane_safety import open_ground_lane
from match_store import load_match,save

def filter_case(pair):
    events=cases(pair)
    if not events:return []
    g=load_match(Path(pair[0]));rs=g["decisions"]
    return [e for e in events if forward_support(rs[e["tick"]]["state"],e["mate"]) and
            open_ground_lane(rs[e["tick"]]["state"],e["mate"],e["key"])]
def run():
    assert json.loads((OUT/"ground-lane-retrospective.json").read_text())["passed"]
    folder=DEFENSE/"full-delay/confirmation"
    ids=json.loads((folder.parent/"design.json").read_text())["seeds"]["confirmation"]
    paths=[(folder/l/"usual"/f"match-{s}.json",folder/"referee"/f"{l}-usual-match-{s}.json") for l,ss in ids.items() for s in ss]
    seen={row["seed"] for stage in ("test","fresh") for row in json.loads((OUT/(stage+"-release-cases.json")).read_text())}
    assert len(paths)==60 and not seen.intersection(s for ss in ids.values() for s in ss)
    for p,q in paths:assert p.exists() and q.exists()
    save(OUT/"independent-lane-design.json",dict(seeds=ids,method="Previously unused complete matches with the frozen player. Select all live release decisions passing the same forward outlet and current and projected ground lane criteria. Replay exactly one action change. Require fewer offsides, a gain in either completions or controlled ticks, and no drop in goals scored or rise in goals conceded."))
    with ProcessPoolExecutor(max_workers=2) as p:events=[r for g in p.map(filter_case,paths) for r in g]
    save(OUT/"lane_reserve-release-cases.json",events);print("independent positions",len(events),flush=True)
if __name__=="__main__":run()
