"""Test how the first defender approaches the centre restart in full medium matches."""
from collections import Counter

from audit_centre_restarts import OUT,metrics,sequences
from centre_restart import GUIDE,briefing
from match_analysis import score_totals
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import SCENARIO,fixtures
from test_running_ball import compare
from test_transition_handoff import settings


def measure(stage,mode,seeds):
    cfg=settings("original")
    if mode!="original":
        cfg["centre_restart"]=dict(approach=mode,system=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX)
    scores=[];cases=[];choices=Counter()
    for g in fixtures(OUT/stage/mode,cfg,seeds):
        scores.append(g["score"])
        cases.extend(sequences(g))
        if mode=="original":
            continue
        for i,row in enumerate(g["decisions"]):
            cue=briefing(g,i)
            if cue:
                assert row["reply"] in cue[1]
                choices.update(choices=1,steered=row["reply"]==cue[1][1])
    return dict(**score_totals(scores),scores=scores,balls=dict(metrics(cases),**choices))


if __name__=="__main__":
    compare(OUT,dict(development=list(range(11373,11393)),confirmation=list(range(11393,11433))),
            ("original","contest","delay"),measure,
            "Give the nearest starting defender an early read of an opposing centre restart. Test closing the next "
            "touch or protecting a position two metres goal-side. Stop after 1.6 seconds, on a change of controlled "
            "shirt, or when the ball is played away. Require better clean wins or goals conceded with neither worse, "
            "within one win and at least 85% of goals scored, on 20 then 40 matches before frozen qualification.")
