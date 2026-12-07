"""Grade the reference's move and the public-state imitation on held-out native box entries."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import sleep

from collect_hard_context_examples import OUT as PRIOR, folders as prior_fixtures
from compare_clean_defenses import frozen_json
from evaluate_tamakeri import SOURCE as REF
from hard_demonstration_read import logits
from hard_evals import check, read, signature, verified_game
from label_hard_carrier_decisions import engine, label
from match_store import save
from player_context import ACTION_KEYS
from replay_box_entry_choices import OUT as PAIRS, fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE, buttons


OUT = NATIVE/"reference"


def project(job):
    group,path = job
    dest = OUT/group/path.name
    signature_ = signature(path)
    if dest.exists():
        check(read(dest)["source"]==signature_,"Changed reference source")
        return
    native = read(PAIRS/group/path.name)
    check(native["hashes"]["match"]==signature_,"Changed native openings")
    labels = label(job,OUT/"native-labels",__file__) if native["events"] else []
    by_tick = {r["tick"]:r for r in labels}
    model = read(PRIOR/"model.json")
    game = verified_game(path.parent,int(path.stem[6:]))
    rows = game["decisions"]
    events = []
    for e in native["events"]:
        tick = e["tick"]
        usual = rows[tick]["reply"]
        s = rows[tick]["state"]
        legal = set(buttons(s,usual))&set(ACTION_KEYS)
        scores = logits(rows,tick,game["features"]["demonstration_scout"],model["spatial"],model)
        student = max((k for k in ACTION_KEYS if k in legal), key=lambda k:scores[ACTION_KEYS.index(k)])
        teacher = by_tick.get(tick)
        if teacher:
            check(teacher["aim"] is None and teacher["button"] in legal,"Reference produced an unavailable defensive input")
        events.append(dict(tick=tick,usual=usual,reference=teacher["button"] if teacher else None,
                           imitation=student))
    save(dest,dict(seed=game["seed"],source=signature_,events=events))


def grade(group,paths):
    totals = {k:Counter() for k in ("usual","reference","imitation")}
    coverage = Counter()
    for path in paths:
        observed, projected = read(NATIVE/group/path.name),read(OUT/group/path.name)
        check(observed["source"]==projected["source"],"Different native replay")
        for e,p in zip(observed["events"],projected["events"],strict=True):
            check(e["tick"]==p["tick"] and e["usual"]==p["usual"],"Mismatched first movement")
            base = e["arms"][e["usual"]]
            coverage.update(cases=1,reference_available=int(p["reference"] is not None),
                            imitation_matches_reference=int(p["reference"]==p["imitation"]))
            for name,c in totals.items():
                key = p[name] or e["usual"]
                z = e["arms"][key]
                c.update(changed=int(key!=e["usual"]),conceded=int(z["conceded"]),scored=int(z["scored"]),
                         regains=int(z["regain"] is not None),penalties=int(z["penalty"]),box_ticks=z["box_ticks"],
                         saved=int(base["conceded"] and not z["conceded"]),introduced=int(z["conceded"] and not base["conceded"]))
    usual = totals["usual"]
    qualified = {k:(v["changed"]>=3 and v["conceded"]<usual["conceded"] and v["scored"]>=usual["scored"]
                    and v["regains"]>=usual["regains"] and v["penalties"]<=usual["penalties"])
                 for k,v in totals.items() if k!="usual"}
    return dict(coverage=coverage,totals=totals,qualified=qualified)


def main():
    groups = fixtures()
    OUT.mkdir(exist_ok=True)
    old = {p.stem for paths in prior_fixtures().values() for p in paths}
    check(not any(p.stem in old for paths in groups.values() for p in paths),"Old imitation seeds overlap this test")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model=signature(REF/"models/1679.pth"),
        snapshot=signature(PRIOR/"model.json"),raw_history=signature(Path(engine.__code__.co_filename)),
        native=signature(NATIVE/"design.json"),method="Compare one input from the frozen TamakEriFever policy and "
        "one from its existing public-state imitation with the actual incumbent input. The reference sees the real "
        "eight raw states and their preceding native actions. With an unsupported control in its history, keep the "
        "incumbent for the reference arm and report coverage. The imitation sees only present and preceding public "
        "observations and executed actions, with the same legal defensive menu. Neither model sees future outcomes. "
        "Grade five-second causal replays. To show the imitation as a prompt option require fewer concessions, "
        "preserved goals for and secure regains, no extra opposing penalties and at least three changed decisions "
        "in each of 40 and 60 held-out games."))
    (OUT/"native-labels").mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        for group,paths in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            (OUT/"native-labels"/group).mkdir(exist_ok=True)
            list(pool.map(project,[(group,p) for p in paths]))
            print(group,len(paths),"reference decisions reconstructed",flush=True)
    results = {}
    for group,paths in groups.items():
        while not all((NATIVE/group/p.name).is_file() for p in paths):
            sleep(4)
        results[group] = grade(group,paths)
        save(OUT/(group+"-result.json"),results[group])
        print(group,results[group],flush=True)
    save(OUT/"decision.json",dict(advance_imitation=all(results[g]["qualified"]["imitation"] for g in ("public","archived"))))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        path,group=Path(sys.argv[2]),sys.argv[3]
        events=read(PAIRS/group/path.name)["events"]
        engine(path,group,sample_ticks={e["tick"] for e in events})
    else:
        main()
