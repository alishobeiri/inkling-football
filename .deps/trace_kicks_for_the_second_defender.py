"""Record native deliberate foot contacts on the four disjoint defensive fixture sets."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from attribute_native_offside_touches import replay_touches
from compare_clean_defenses import frozen_json
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check, read, signature, verified_game
from locate_first_goals_against_the_sprint_player import DELIBERATE
from mark_the_pass_while_a_teammate_closes import NAME
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures


OUT = study(NAME)/"before-the-carrier-kicks"


def record(job):
    group,path=job
    dest=OUT/group/path.name
    stamp=signature(path)
    if dest.is_file():
        result=read(dest)
        check(result["source"]==stamp,"Fixture changed since contact recording")
        return
    g=verified_game(path.parent,int(path.stem[6:]))
    rows=g["decisions"]
    check(len(rows)==3001 and g["finished"],"Incomplete fixture")
    touches=physical_log(replay_touches(path,g,range(len(rows)),True))
    kicks=[e for e in touches if e["kind"]==0 and e["action"] in DELIBERATE]
    save(dest,dict(source=stamp,seed=g["seed"],score=g["score"],kicks=kicks))


def main():
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),native=signature(Path(replay_touches.__code__.co_filename)),
        groups={g:[str(p) for p in paths] for g,paths in groups.items()},
        method="Replay 200 archived full Hard games. Verify all 3,001 observations and the final state. Save "
        "the native time, taker, action and engine-selected target at each deliberate kick for either team."))
    with ProcessPoolExecutor(3) as pool:
        for group in ("train","tune","public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            list(pool.map(record,[(group,p) for p in groups[group]]))
            print(group,len(groups[group]),"complete match contact records",flush=True)


if __name__=="__main__":
    main()
