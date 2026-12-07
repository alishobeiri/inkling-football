"""Only redirect the offside-prone pass when the onside support runner also advances the ball."""
import json,sys
from pathlib import Path
from check_kick_release_aim import OUT
from kick_release_aim import forward_support
from match_store import load_match,save
from select_release_situations import accepted,stats

def run(stage):
    note=dict(rule="forward_support",trigger="Use the same sampled alternative only if its recipient is already at least two metres ahead of the ball at button release. Derived from the goals lost in the first cohort. Freeze before scoring that condition on the second cohort. The same pass timing, review wording, branch horizons, sample-size and score criteria apply.")
    design=OUT/"forward-support-design.json"
    if design.exists():assert json.loads(design.read_text())==note
    else:save(design,note)
    if stage=="fresh":assert json.loads((OUT/"forward-support-test.json").read_text())["passed"]
    chosen=[]
    for p in sorted(OUT.glob("release-"+stage+"-*/seed-*.json")):
        rs=json.loads(p.read_text())["records"]
        if not rs:continue
        g=load_match(Path(rs[0]["event"]["path"]))
        for r in rs:
            e=r["event"];s=g["decisions"][e["tick"]]["state"]
            if forward_support(s,e["mate"]):chosen.append(r)
    v=stats(chosen);ok=accepted(v)
    save(OUT/("forward-support-"+stage+".json"),dict(passed=ok,rule=note["rule"],results=v))
    print(stage,ok,v,flush=True)
if __name__=="__main__":run(sys.argv[1])
