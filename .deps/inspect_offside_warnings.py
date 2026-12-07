from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from label_offside_attempts import OUT
from match_store import load_match,save
from offside_attempt import briefing,facts,log_odds
from player_context import messages_at
from onside_passing import POWER
from sampling_protocol import displayed_keys
from phase_controls import options,keys_for

def one(p):
    g=load_match(p);counts=Counter();cfg=json.loads((OUT/"warning-model.json").read_text())
    alternative=dict(g,features=dict(g["features"],offside_attempt=cfg))
    for i,r in enumerate(g["decisions"]):
        cue=briefing(alternative,i)
        if not cue:continue
        keys=displayed_keys(messages_at(g,i)[1]["content"],keys_for(*options(g["features"])))
        k=r["reply"];warned=k in POWER and log_odds(facts(g["decisions"],i,k),cfg["model"])>=cfg["cut"]
        counts["opportunities"]+=1;counts["actual_blocked"]+=warned;counts["preference_blocked"]+=cue[1] in POWER and cue[1] not in cue[2]
        counts["prior_retained"]+=k in cue[2]
        counts["support_turn_offered"]+="turn toward" in cue[0]
        counts["safe_pass_offered"]+=any(a in POWER for a in cue[2])
        counts["actual_nonpass"]+=k not in POWER
        counts["prior_"+k]+=1
    return p.parents[1].name,counts
if __name__=="__main__":
    ps=list((OUT/"paired/development").glob("*/usual/match-*.json"));summary={l:Counter() for l in ("hard","medium")}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for l,c in pool.map(one,ps):summary[l].update(c)
    save(OUT/"paired/development/warnings.json",summary);print(summary)
