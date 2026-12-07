"""Estimate full-match effects of steering a release to a forward onside teammate."""
import json,sys
from check_kick_release_aim import OUT as SOURCE
from compare_dribble_pursuit import compare
from compare_referee_offsides import review
from kick_release_aim import SYSTEM,briefing
from match_store import save
from probe_contested_outlet import OFFICIAL

OUT=SOURCE/"forward-support-matches"
SEEDS={"development":{"hard":list(range(16765,16785)),"medium":list(range(16765,16775))},
       "confirmation":{"hard":list(range(16785,16825)),"medium":list(range(16785,16805))}}
def run(stage):
    OUT.mkdir(exist_ok=True)
    checks={s:json.loads((SOURCE/("forward-support-"+s+".json")).read_text()) for s in ("test","fresh")}
    design=dict(rule="forward_support",branch_gate={s:v["passed"] for s,v in checks.items()},
        purpose="The forward outlet prevented offsides and increased completions and goals scored in each matched replay set. One extra ten-second concession on the second set failed the branch qualification. Run a separate exploratory full-match test to measure the actual effect on scores and verified offsides. Keep the player frozen. Require the existing match score comparison and fewer confirmed offsides with neither difficulty worsening in both new cohorts, before attempting official medium qualification.")
    file=OUT/"study.json"
    if file.exists():assert json.loads(file.read_text())==design
    else:save(file,design)
    for r in checks.values():
        d=r["results"]["delta"];assert d["completed"]>0 and d["offsides"]<0 and d["gf"]>0
    if stage=="confirmation":
        assert json.loads((OUT/"development.json").read_text())["selected"]=="guard"
    compare(stage,OUT,SEEDS,{"usual":"Current offside-aware player","guard":"At button release, re-aim an at-risk pass only if a clearly onside teammate with an open lane is at least two metres farther upfield than the ball."},
        "kick_release_aim",briefing,SYSTEM,OFFICIAL,dict(rule="forward_support"))
    if stage!="design":review(OUT,stage)
if __name__=="__main__":run(sys.argv[1])
