"""Check the two coached moments, then play against public and separate Hard opponents."""
from pathlib import Path

from hard_evals import check, read, verified_game
from match_store import save
from play_defensive_context_through_full_time import main as play, settings, study
from protect_the_direction_of_our_keeper_pass import SYSTEM, offer
from test_counterattack_outlet_context import cached_player
from trace_first_control_in_our_box import FIXTURES
from trace_our_last_pass_before_a_concession import OUT


def main():
    paths={int(Path(v).stem[6:]):Path(v) for v in read(FIXTURES)["fixtures"]}
    decisions=[]
    for packet in read(OUT/"paired-ground-passes.json")["records"]:
        seed=packet["seed"]
        path=paths[seed]
        game=verified_game(path.parent,seed)
        cache=cached_player(path.parent)
        try:
            original=packet["arms"]["usual"]["physical"]
            for t in range(packet["tick"],packet["tick"]+original["tick"]+1):
                key=game["decisions"][t]["reply"]
                if result:=offer(game,t,key):
                    phase,text,alternate=result
                    choice=cache.choose(text,SYSTEM)
                    check(choice in (key,alternate),"Unlisted keeper pass response")
                    decisions.append(dict(seed=seed,tick=t,phase=phase,usual=key,alternative=alternate,
                                          choice=choice,observation=text))
                    break
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
    check(len(decisions)==2 and {d["phase"] for d in decisions}=={"before_pass","during_windup"},
          "The prompt missed one of the two physical failure mechanisms")
    save(OUT/"focal-hosted-choices.json",decisions)
    print([(d["phase"],d["usual"],d["choice"]) for d in decisions],flush=True)
    if all(d["choice"]==d["usual"] for d in decisions):
        return
    policy="keep-ground-outlet"
    play(policy)
    if read(study(policy)/"scorecard.json")["passed"]:
        check(settings(policy+"-archive")==read(study(policy)/"design.json")["coaching"],"Ground outlet read changed")
        play(policy+"-archive")


if __name__=="__main__":
    main()
