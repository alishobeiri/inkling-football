"""Separate fleeting recoveries from spells that had time or multiple teammates on the ball."""
from collections import Counter,defaultdict
import json
from pathlib import Path

from audit_defensive_choices import scoring_attacks
from audit_last_control import losses
from audit_own_half_losses import OUT
from branch_runner_or_carrier import LATEST
from match_store import load_match,save
from test_circulation import OUT as PROJECT


def measure(folder):
    totals=defaultdict(Counter)
    for p in sorted(folder.glob("match-*.json")):
        g=load_match(p)
        rows=g["decisions"]+[dict(state=g["final_state"])]
        goals={a["tick"] for a in scoring_attacks(g)[0]}
        for loss in losses(g):
            t=loss["last_control"]
            score=rows[t]["state"]["score"]
            if rows[t]["state"]["ball"][0]>=0:
                continue
            owned=[]
            prior=None
            for j in range(t,-1,-1):
                s=rows[j]["state"]
                if s["mode"]!="normal" or s["score"]!=score:
                    break
                if s["possession"][0]==1:
                    prior=j
                    break
                if s["possession"][0]==0:
                    owned.append(j)
            first=owned[-1]
            players={rows[j]["state"]["possession"][1] for j in owned}
            if prior is not None and len(players)==1 and t-first+1<=5:
                kind="recovery lasting at most half a second"
            elif len(players)>1:
                kind="another teammate controlled the ball"
            else:
                kind="other single-player possession"
            start=rows[first]["state"]
            goal=loss["lost"] in goals
            for key in ("all",kind):
                totals[key].update(turnovers=1,goals=goal,
                                   ball_moving_toward_our_goal_at_least_6m_s=start["ball_direction"][0]*54.4<=-.6,
                                   goals_with_that_ball_velocity=goal and start["ball_direction"][0]*54.4<=-.6)
    return dict(matches=len(list(folder.glob("match-*.json"))),totals=totals)


if __name__=="__main__":
    fresh=Path(json.loads((PROJECT/"risky-regains/possession-pass/hosted-receiver/match-result-qualification.json").read_text())["fresh"])
    stages=dict(previous20=LATEST,previous40=PROJECT/"confirmation/draw",fresh20=fresh)
    result={stage:measure(p) for stage,p in stages.items()}
    total=defaultdict(Counter)
    for v in result.values():
        for k,c in v["totals"].items():
            total[k].update(c)
    save(OUT/"possession-before-loss.json",dict(stages=result,overall=total))
    print(total)
