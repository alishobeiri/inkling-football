"""Verify the normal 3,001-decision launcher reproduces the evaluated box-direction coaching."""
from pathlib import Path
from shutil import copyfile

from box_movement_policy import runtime
from compare_clean_defenses import frozen_json
from hard_evals import CACHE,TRIALS,check,identity,play_block,put_profile,read,signature,verified_game
from match_store import save
from offer_a_different_run_in_the_box import PLAYER
from play_the_distinct_box_directions import OUT as MATCHES
from replay_box_entry_choices import PARENT,fixtures


OUT=TRIALS/"box-directions-player-v1"


def prepare():
    profiles=OUT/"players"
    current,candidate=profiles/"current", profiles/"challenger"
    put_profile(PARENT/"players/current",current)
    candidate.mkdir(parents=True,exist_ok=True)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (candidate/name).exists():
            copyfile(current/name,candidate/name)
        check(signature(candidate/name)==signature(current/name),"Weights or tactics changed")
    frozen_json(candidate/"features.json",dict(read(PLAYER/"features.json"),compare_distinct_box_directions=True))
    frozen_json(OUT/"experiment.json",dict(runtime=runtime(),current=identity(current),challenger=identity(candidate),
        development={g:signature(MATCHES/(g+"-scorecard.json")) for g in ("public","archived")},
        method="Reproduce the button and score in each of three already evaluated native Hard fixtures. "
        "Cover a changed clean result, a change while the clean result is preserved, and an identical trajectory. "
        "The normal runner samples decisions from the hosted checkpoint and its verifier checks all pitch states."))
    return candidate


def main():
    check(read(MATCHES/"decision.json")["advance"],"Both full-match development tests must pass")
    candidate=prepare()
    chosen={}
    for path in fixtures()["public"]:
        [row]=read(MATCHES/"public"/path.name.replace("match-","seed-"))["records"]
        def clean(s):
            return s[0]>s[1]==0
        name=("unchanged" if row["first_changed_frame"] is None else
              "clean result changed" if clean(row["current"])!=clean(row["challenger"]) else "other changed movement")
        chosen.setdefault(name,(path,row))
    check(len(chosen)==3,"Missing replay coverage")
    dest=OUT/"normal-entrypoint"
    play_block(candidate,dest,[r["seed"] for _,r in chosen.values()],CACHE)
    result={}
    for name,(path,r) in chosen.items():
        g=verified_game(dest,r["seed"])
        original=verified_game(path.parent,r["seed"])
        tape="".join(row["reply"] for row in original["decisions"])
        if "buttons" in r:
            tape=tape[:r["tick"]]+r["buttons"]
        check(g["score"]==r["challenger"] and "".join(row["reply"] for row in g["decisions"])==tape,
              "Normal match does not reproduce development")
        result[name]=dict(seed=g["seed"],score=g["score"],verified_buttons=len(tape))
    save(OUT/"entrypoint.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
