"""Compare eligible pressure and its live release with the unmodified full-match sprint player."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_box_cover_on_the_sprint_player import compare
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from match_store import save
from play_defensive_context_through_full_time import main as play,settings,study
from press_only_with_a_reachable_defender import offer
from replay_box_entry_choices import fixtures
from score_pressing_when_the_challenge_is_reachable import OUT as DRILL
from trace_the_sprint_players_matches import load,trace_path


NAME="press-in-reach"


def eligible(job):
    group,p=job
    trace=trace_path(group,p)
    data=load(trace)
    seed=data["seed"]
    original="reassess-duel-speed"+("-archive" if group=="archived" else "")
    packet=study(original)/original/f"seed-{seed}.json"
    check(data["hashes"]==[signature(p),signature(packet)],"Speed player's source changed")
    record=read(packet)["records"][0]
    tape=data["tape"]
    states=data["states"]
    check(len(tape)==record["decisions"]==3001 and len(states)==len(tape)+1 and
          states[-1]["score"]==record["challenger"],"Incomplete speed trajectory")
    memory={}
    opportunities=[]
    for t in range(1,len(tape)):
        found=offer(memory,t,states[t-1],states[t],tape[t])
        if found:
            _,key=found
            opportunities.append(dict(tick=t,reachable=key))
    return dict(seed=seed,trajectory=signature(trace),packet=str(packet),opportunities=opportunities)


def run(group,paths):
    suffix="-archive" if group=="archived" else ""
    policy=NAME+suffix
    folder=study(policy)
    (folder/policy).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        results=list(pool.map(eligible,[(group,p) for p in paths]))
    identical=sorted(r["seed"] for r in results if not r["opportunities"])
    sentinel=identical[0] if identical else None
    proofs=[]
    for r in results:
        if r["opportunities"] or r["seed"]==sentinel:
            continue
        record=read(Path(r["packet"]))["records"][0]
        target=folder/policy/f'seed-{r["seed"]}.json'
        # The new coach delegates to the speed player at every tick. No press memory can exist
        # until at least one offer, so a verified parent tape with zero offers is also its full tape.
        unchanged=dict(record,unopposed_run_choices=[],unchanged_speed_trajectory=r["trajectory"])
        frozen_json(target,dict(records=[unchanged]))
        proofs.append(r["seed"])
    save(folder/"availability.json",dict(fixtures=results,reused_identical=proofs,native_control_seed=sentinel))
    play(policy)
    if sentinel is not None:
        actual=read(folder/policy/f"seed-{sentinel}.json")["records"][0]
        ref=next(r for r in results if r["seed"]==sentinel)
        parent=read(Path(ref["packet"]))["records"][0]
        check(not actual["unopposed_run_choices"] and all(actual.get(k)==parent.get(k)
              for k in ("buttons","first_changed_frame","challenger","end")),"Native no-offer match diverged")
    return compare(group,"reassess-duel-speed"+suffix,policy,"unopposed_run_choices") and read(folder/"scorecard.json")["passed"]


def main():
    check(all(read(DRILL/(g+"-result.json"))["passed"] for g in ("public","archived")),"Reachable pressure missed its drill")
    groups=fixtures()
    dest=study(NAME)
    dest.mkdir(exist_ok=True)
    frozen_json(dest/"paired-plan.json",dict(code=signature(Path(__file__)),config=settings(NAME),
        method="Use Inkling's original central-run prompt only if one projected defender can reach within "
        "two metres by 0.6 s. Accept a press only when Inkling selects that defender. Let Inkling play "
        "the resulting match and decide its release. Verify each native suffix, applied pressure and release. "
        "For verified parent tapes with zero possible offers on all 3,001 actions, reuse the full match "
        "by input identity and rerun one such fixture per cohort as a control. Compare against the original "
        "and the speed player. Advance to the sixty only if both public full-match gates pass."))
    if run("public",groups["public"]):
        run("archived",groups["archived"])


if __name__=="__main__":
    main()
