"""Replay the engine's physical contacts at own-half turnovers in the fresh hard fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys

from confirm_spaced_clean_results import OUT
from match_store import save
from play_crowded_warning import read
from review_current_hard_goals import cases
from trace_current_home_turnovers import analyze
from trace_native_concessions import scan


def trace(path):
    score,events=cases(path)
    goals=[e for e in events if e["origin"]=="own_half_turnover"]
    if not goals:return []
    folder=path.parent/"physical-contacts"
    folder.mkdir(exist_ok=True)
    native=scan((path,folder))
    assert native["score"]==score and len(native["conceded"])==score[1]
    return analyze((path,goals,folder/path.name))


def main(stages):
    results={};records={}
    with ProcessPoolExecutor(3) as pool:
        for arm in ("current","warning"):
            paths=[p for stage in stages for p in sorted(OUT.glob(stage+"-*/"+arm+"/match-*.json"))]
            assert len(paths)==40*len(stages)
            items=[r for batch in pool.map(trace,paths) for r in batch]
            stats=read(OUT/("review-"+"-".join(stages)+".json"))[arm]
            assert len(items)==stats["all_goal_origins"]["own_half_turnover"]
            records[arm]=items
            results[arm]=dict(all=Counter(r["kind"] for r in items),first=Counter(r["kind"] for r in items if r["first"]),
                              first_short_control=sum(r["first"] and r["touch_ticks"]<=5 for r in items))
    save(OUT/("physical-"+"-".join(stages)+".json"),dict(summary=results,records=records));print(results,flush=True)


if __name__=="__main__":main(sys.argv[1:])
