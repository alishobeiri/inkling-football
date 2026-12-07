"""Check the normal hosted match runner against the recorded pass-lane experiment."""
from pathlib import Path
from shutil import copyfile

from compare_clean_defenses import frozen_json
from finish_ground_outlet_matches import state_hash
from hard_evals import CACHE, check, identity, play_block, read, signature, verified_game
from mark_the_pass_while_a_teammate_closes import NAME
from match_store import save
from pass_lane_defense import requests, runtime
from play_defensive_context_through_full_time import PARENT, study
from replay_box_entry_choices import fixtures


def main():
    trial=study(NAME)
    dest=trial/"normal-match-runner"
    profile=dest/"player"
    profile.mkdir(parents=True,exist_ok=True)
    frozen=read(trial/"design.json")
    source=PARENT/"players/current"
    check(identity(source)==frozen["source"],"Benchmark incumbent changed")
    cfg=frozen["coaching"]
    runtime(cfg)
    frozen_json(profile/"features.json",dict(read(source/"features.json"),cover_pass_behind_presser=cfg))
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (profile/name).exists():
            copyfile(source/name,profile/name)
        check(signature(profile/name)==signature(source/name),"Different normal-runner player")
    # This development fixture contains consecutive decisions tracking the same receiver.
    seed=105045155
    original,=[path for path in fixtures()["public"] if path.stem==f"match-{seed}"]
    proof=read(trial/NAME/f"seed-{seed}.json")["records"][0]
    check(proof["source_sha256"]==signature(original),"Reference tape changed")
    play_block(profile,dest/"match",[seed],CACHE)
    game=verified_game(dest/"match",seed)
    base=verified_game(original.parent,seed)
    first=proof["first_changed_frame"]
    expected=[r["reply"] for r in base["decisions"][:first]]+list(proof["buttons"])
    check([r["reply"] for r in game["decisions"]]==expected,"Different native inputs in normal runner")
    check(game["score"]==proof["challenger"] and state_hash(game["final_state"])==proof["end"],
          "Different full-time result in normal runner")
    records=[r["cover_pass_behind_presser"] for r in game["decisions"] if "cover_pass_behind_presser" in r]
    check([{k:v for k,v in r.items() if k!="answers"} for r in records]==proof["lane_cover_choices"],
          "Different covering decisions in normal runner")
    report=dict(seed=seed,decisions=len(expected),score=game["score"],reviews=len(records),
                verified_hosted_votes=sum(len(requests(r)) for r in records),first_change=first)
    save(dest/"result.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
