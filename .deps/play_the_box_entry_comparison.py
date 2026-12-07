"""Compare Inkling's two-movement box-entry prompt with its incumbent through full time."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
import os

from box_entry_read import runtime
from check_reference_footwork_in_our_box import OUT as REFERENCE
from collect_hard_context_examples import OUT as MODEL
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import CACHE, TRIALS, check, first_difference, identity, play_block, put_profile, read, run, signature, verified_game
from match_store import save
from replay_box_entry_choices import PARENT, fixtures


TRIAL = TRIALS / "compare-box-entry-movements-v1"


def prepare(groups):
    current = PARENT/"players/current"
    own = TRIAL/"players/current"
    put_profile(current,own)
    challenger = TRIAL/"players/challenger"
    challenger.mkdir(parents=True,exist_ok=True)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        target = challenger/name
        if not target.exists():
            copyfile(own/name,target)
        check(signature(target)==signature(own/name),"Unexpected tactics or weights")
    frozen_json(challenger/"features.json",dict(read(own/"features.json"),box_entry_read=read(MODEL/"model.json")))
    frozen_json(TRIAL/"experiment.json",dict(source=identity(current),candidate=identity(challenger),runtime=runtime(),
        reference_results={k:signature(REFERENCE/(k+"-result.json")) for k in ("public","archived")},
        method="A single move proposed by the frozen public-state imitation reduced five-second concessions "
        "on both development groups, with two fewer secure regains on one group. Test the full outcome with "
        "Inkling choosing. Offer the incumbent and imitation movement, show carrier, defender and cover plus "
        "where the defender can get in 0.3 seconds. No source label, no future state or reference action is "
        "applied automatically. Use the normal hosted runner and verify all decisions. Screen on 40 paired "
        "Hard matches, then 60 separate games, fresh paired confirmation and two reserved clean-win blocks."))
    for i,block in enumerate(read(PARENT/"design.json")["screen"],1):
        src = PARENT/f"screen-{i}/current"
        dest = TRIAL/f"screen-{i}/current"
        put_profile(own,dest)
        # A repeat of the exact baseline is unnecessary. Link immutable traces and copy metadata.
        for name in ("settings.json","verified-decisions.json","player.txt"):
            target = dest/name
            if not target.exists():
                copyfile(src/name,target)
        for seed in block:
            path = src/f"match-{seed}.json"
            target = dest/path.name
            if not target.exists():
                os.link(path,target)
            check(os.path.samefile(path,target),"Unexpected incumbent trace")
    check(all(identity(p.parent)==identity(own) for p in groups["archived"]),"Separate reference player differs")


def separate(paths):
    player = TRIAL/"players/challenger"
    def block(i):
        chunk = paths[20*i:20*i+20]
        folder = TRIAL/f"separate-{i+1}"/"challenger"
        play_block(player,folder,[int(p.stem[6:]) for p in chunk],CACHE)
        pairs = []
        for path in chunk:
            seed = int(path.stem[6:])
            a,b = verified_game(path.parent,seed),verified_game(folder,seed)
            pairs.append(dict(seed=seed,current=a["score"],challenger=b["score"],first_changed_frame=first_difference(a,b)))
        return pairs
    with ThreadPoolExecutor(2) as pool:
        pairs = [r for batch in pool.map(block,range(3)) for r in batch]
    check(len(pairs)==len({r["seed"] for r in pairs})==60,"Incomplete separate fixtures")
    report = comparison(pairs)
    save(TRIAL/"separate-scorecard.json",report)
    return report


def main():
    groups = fixtures()
    prepare(groups)
    report = run(TRIAL,(None,None),"screen",CACHE)["stages"]["screen"]
    print("Public full matches",report["totals"],report["passed"],flush=True)
    if not report["passed"]:
        save(TRIAL/"decision.json",dict(advance=False,stopped_at="public full matches"))
        return
    report = separate(groups["archived"])
    print("Separate full matches",report["totals"],report["passed"],flush=True)
    if not report["passed"]:
        save(TRIAL/"decision.json",dict(advance=False,stopped_at="separate full matches"))
        return
    report = run(TRIAL,(None,None),"reliability",CACHE)
    save(TRIAL/"decision.json",dict(verdict=report["verdict"],reliability=report["reliability"]))


if __name__ == "__main__":
    main()
