"""Carry a qualifying pass-lane player through the normal Hard confirmation and clean-win blocks."""
from time import sleep
from pathlib import Path

from finish_ground_outlet_matches import state_hash
from hard_evals import CACHE, TRIALS, check, identity, read, run
from mark_the_pass_while_a_teammate_closes import NAME
from match_store import load_match, save
from play_defensive_context_through_full_time import study


def main():
    out=study(NAME)/"normal-match-runner"
    for policy in (NAME,NAME+"-archive",NAME+"-confirmation"):
        card=study(policy)/"scorecard.json"
        while not card.is_file():
            sleep(5)
        if not read(card)["passed"]:
            save(out/"decision.json",dict(advance=False,stopped_at=policy))
            return
    trial=TRIALS/"cover-pass-behind-presser-v1"
    check(identity(trial/"players/challenger")==identity(out/"player"),"Production checkpoint changed")
    check(read(out/"result.json")["decisions"]==3001,"No full production parity check")
    report=run(trial,(None,None),"confirmation",CACHE)
    for phase,suffix in (("screen",""),("confirmation","-confirmation")):
        stage=report["stages"].get(phase)
        check(stage is not None,"Normal runner did not reproduce the completed phase")
        paired=read(study(NAME+suffix)/"scorecard.json")
        check(stage["totals"]==paired["totals"] and stage["passed"]==paired["passed"],
              "Normal runner and fully replayed experiment disagree")
        for pair in stage["pairs"]:
            trial_name=NAME+suffix
            seed=pair["seed"]
            record,=read(study(trial_name)/trial_name/f"seed-{seed}.json")["records"]
            first=record["first_changed_frame"]
            baseline=load_match(Path(pair["traces"]["current"]))
            player=load_match(Path(pair["traces"]["challenger"]))
            expected=[r["reply"] for r in baseline["decisions"][:first]]+list(record.get("buttons",""))
            check([r["reply"] for r in player["decisions"]]==expected and
                  state_hash(player["final_state"])==record.get("end",state_hash(baseline["final_state"])),
                  "Normal-runner trajectory differs from the frozen player's verified trajectory")
    report=run(trial,(None,None),"reliability",CACHE)
    save(out/"decision.json",dict(advance=True,verdict=report["verdict"],reliability=report["reliability"]))


if __name__=="__main__":
    main()
