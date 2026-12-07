"""See whether the forward pass is still a useful option when the lane is open now and through the kick."""
import json
from pathlib import Path
from check_kick_release_aim import OUT
from kick_release_aim import forward_support
from release_lane_safety import open_ground_lane
from match_store import load_match,save
from select_release_situations import accepted,stats

def run():
    spec=dict(reason="In one concession the onside outlet was ahead. The estimated lane to the runner's future position looked clear, but an opponent was just 1 m from the current passing line and intercepted within 0.9 s. For a ground pass require at least 2 m of lane clearance now and projected three ticks forward, with 3 m of room for the projected receiver. Keep the previous forward-runner requirement. Apply to existing sampled branches for diagnosis only. Both have been inspected. Require a newly replayed, disjoint set before a further full test.")
    save(OUT/"ground-lane-design.json",spec);groups={}
    for stage in ("test","fresh"):
        chosen=[]
        for p in sorted(OUT.glob("release-"+stage+"-*/seed-*.json")):
            rows=json.loads(p.read_text())["records"]
            if not rows:continue
            g=load_match(Path(rows[0]["event"]["path"]))
            for r in rows:
                e=r["event"];s=g["decisions"][e["tick"]]["state"]
                if forward_support(s,e["mate"]) and open_ground_lane(s,e["mate"],e["key"]):
                    chosen.append(r)
        groups[stage]=stats(chosen)
    passed=all(accepted(v) for v in groups.values())
    save(OUT/"ground-lane-retrospective.json",dict(passed=passed,groups=groups))
    print(passed,[(s,v["aim"]["positions"],v["delta"]) for s,v in groups.items()])
if __name__=="__main__":run()
