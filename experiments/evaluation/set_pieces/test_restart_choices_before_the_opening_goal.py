"""Test one change to the three-way restart policy and replicate on disjoint fixtures."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from choose_a_driven_free_kick import model, proposal
from compare_box_cover_on_the_sprint_player import compare
from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from match_store import save
from play_defensive_context_through_full_time import main as play, settings, study
from replay_box_entry_choices import fixtures
from reuse_identical_full_football_matches import install_absent, same
from trace_the_sprint_players_matches import load, trace_path


NAME = "restart-while-scoreless"


def scan(job):
    group,p=job
    trace=trace_path(group,p)
    d=load(trace)
    base="reassess-duel-speed"+("-archive" if group=="archived" else "")
    packet=study(base)/base/f'seed-{d["seed"]}.json'
    parent=read(packet)["records"][0]
    check(d["hashes"]==[signature(p),signature(packet)] and len(d["tape"])==parent["decisions"]==3001
          and len(d["states"])==3002 and d["states"][-1]["score"]==parent["challenger"],"Wrong parent trajectory")
    rows=[dict(state=s) for s in d["states"]]
    offers=[]
    for t,key in enumerate(d["tape"]):
        if rows[t]["state"]["score"] != [0,0]:
            break
        if key=="h" and proposal(rows,t,key,model()) is not None:
            offers.append(t)
    return dict(seed=d["seed"],trace=signature(trace),packet=str(packet),offers=offers)


def run(group,paths):
    suffix="-archive" if group=="archived" else ""
    key=NAME+suffix
    dest=study(key)
    (dest/key).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(scan,[(group,p) for p in paths]))
    zeros=sorted((r for r in rows if not r["offers"]),key=lambda r:r["seed"])
    for row in zeros[1:]:
        src=read(Path(row["packet"]))["records"][0]
        target=dest/key/f'seed-{row["seed"]}.json'
        install_absent(target,dict(src,driven_restart_choices=[],unchanged_speed_trajectory=row["trace"]))
        check(same(read(target)["records"][0],src,["driven_restart_choices"]),"Reused inputs differ")
    control=zeros[0]["seed"] if zeros else None
    save(dest/"possible-offers.json",dict(fixtures=rows,native_control=control))
    play(key)
    if zeros:
        parent=read(Path(zeros[0]["packet"]))["records"][0]
        actual=read(dest/key/f"seed-{control}.json")["records"][0]
        check("unchanged_speed_trajectory" not in actual and same(actual,parent,["driven_restart_choices"]),
              "Independent scoreless no-offer control diverged")
    passed=compare(group,"reassess-duel-speed"+suffix,key,"driven_restart_choices")
    openings={r["seed"]:r["offers"] for r in rows}
    direct=read(dest/"against-sprint-player.json")
    for pair in direct["pairs"]:
        t=pair["first_changed_frame"]
        if t is not None:
            check(t in openings[pair["seed"]],"First difference outside a scoreless free kick")
    return passed and read(dest/"scorecard.json")["passed"]


def main():
    prior=study("driven-free-kicks")/"against-sprint-player.json"
    result=read(prior)
    check(not result["passed"] and not result["checks"]["protect_goals_against"],"Expected three-way restart comparison")
    dest=study(NAME)
    dest.mkdir(exist_ok=True)
    frozen_json(dest/"paired-plan.json",dict(code=signature(Path(__file__)),prior=signature(prior),settings=settings(NAME),
        method="After seeing the public differences by score at the first changed kick, restrict the three-way "
        "delivery prompt to 0–0. Keep exactly the same estimator, votes, native buttons and sprint behavior. "
        "Run complete games against the current sprint player. Scan every input on its verified scoreless "
        "trajectory for possible offers, reuse proved identical games and replay one no-offer control. "
        "Check every first changed input against the eligible scoreless windows. Use all 40 public fixtures "
        "and advance to the 60 separate fixtures only if the public gates pass."))
    paths=fixtures()
    for group in ("public","archived"):
        if not run(group,paths[group]):
            break


if __name__=="__main__":
    main()
