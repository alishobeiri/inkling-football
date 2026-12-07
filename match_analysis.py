"""Summarize scored goals, defensive breakdowns, and observed pass outcomes from saved Inkling matches."""
import argparse
from collections import Counter
import json
from pathlib import Path

from match_store import after, load_match
from passing_reward import passing_stats
from own_half_possessions import own_half_outcomes
from possession_endings import endings, rates as possession_rates
from crossing_play import crossing_stats


def score_totals(scores):
    wins = sum(a>b for a,b in scores)
    draws = sum(a==b for a,b in scores)
    return dict(wins=wins, draws=draws, losses=len(scores)-wins-draws,
                goals_for=sum(a for a,b in scores), goals_against=sum(b for a,b in scores),
                clean_sheets=sum(b==0 for a,b in scores), clean_wins=sum(a>0 and b==0 for a,b in scores))


def goal_rates(stats):
    games = stats["wins"] + stats["draws"] + stats["losses"]
    scored = stats["goals_for"] / games
    conceded = stats["goals_against"] / games
    return dict(scored_per_match=scored, conceded_per_match=conceded,
                goal_difference_per_match=(stats["goals_for"] - stats["goals_against"]) / games)


def match_result_rank(stats):
    """Give a goal scored and a goal prevented the same weight."""
    return goal_rates(stats)["goal_difference_per_match"]


def analyze(game):
    rows = game["decisions"]
    ours = []
    actions = Counter()
    outcomes = Counter()
    goals = []
    pending = None
    for i,r in enumerate(rows):
        state, action = r["state"], r["action"]
        team,player = state["possession"]
        if pending is not None:
            passer, frame = pending
            if team == 1:
                outcomes["intercepted"] += 1
                pending = None
            elif team == 0 and player != passer:
                outcomes["reached_teammate"] += 1
                pending = None
            elif r["frame"]-frame > 40 or action in ("long_pass","high_pass","short_pass","shot") and team==0:
                outcomes["unresolved"] += 1
                pending = None
        if team==0 and player==state["active"]:
            ours.append(state["ball"][0])
            actions[action] += 1
            if "pass" in action:
                pending = player,r["frame"]
        end = after(game,i)
        if state["score"] != end["score"]:
            start = max(0,i-8)
            goals.append(dict(frame=r["frame"],scored=end["score"][0] > state["score"][0],score=end["score"],
                              build_up=[dict(frame=d["frame"], owner=d["state"]["possession"], active=d["state"]["active"],
                                             ball=d["state"]["ball"][:2], action=d["action"]) for d in rows[start:i+1]]))
            if pending is not None:
                outcomes["unresolved"] += 1
                pending = None
    if pending is not None:
        outcomes["unresolved"] += 1
    # Between-decision touches are unobservable in older, sparsely sampled matches.
    possession=None
    if (rows and len(rows)==game.get("frames") and "ours_active" in rows[0]["state"]
            and all(r["frame"]==i for i,r in enumerate(rows))):
        spells=endings(game)
        possession=dict(counts=spells,per_100_possessions=possession_rates(spells))
    return dict(seed=game["seed"],score=game["score"],finished=game["finished"],decisions=len(rows),
                on_ball_decisions=len(ours),on_ball_opponent_third=sum(x>1/3 for x in ours),
                on_ball_penalty_area=sum(x>.7 for x in ours),on_ball_actions=dict(actions),
                pass_outcomes=dict(outcomes),open_play_passing=passing_stats(game,track_retention=True),
                own_half_possessions=own_half_outcomes(game),
                whole_pitch_possession=possession,
                open_play_crossing=crossing_stats(game),goals=goals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("matches",nargs="+",type=Path)
    args=p.parse_args()
    for file in args.matches:
        rec=analyze(load_match(file))
        print(json.dumps({k:v for k,v in rec.items() if k!="goals"}))
