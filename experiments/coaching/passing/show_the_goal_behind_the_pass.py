"""Compare the outlet read with and without the position of the posts beyond the keeper."""
from pathlib import Path

from compare_clean_defenses import frozen_json
from grade_keeper_outlets_before_contact import line_at_goal
from hard_evals import check, read, signature, verified_game
from match_store import save
from protect_the_direction_of_our_keeper_pass import SYSTEM, offer
from short_pass_projection import projected
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player
from trace_first_control_in_our_box import FIXTURES
from trace_our_last_pass_before_a_concession import OUT as PARENT


OUT = PARENT/"show-the-posts"


def describe(s):
    offset = line_at_goal(metres(s["ball"]), projected(s,"ours",0,4))
    if offset is None:
        return ""
    if abs(offset) <= 3.66:
        where = f'between our posts, {abs(offset):.1f} m from the centre of our goal'
    else:
        where = f'{abs(offset)-3.66:.1f} m outside our nearest post'
    return (f'If a ground pass through the keeper’s projected position runs past him, its straight line '
            f'crosses {where}. Defender clearance along a pass does not measure this own-goal risk. ')


def main():
    OUT.mkdir(exist_ok=True)
    choices = PARENT/"focal-hosted-choices.json"
    frozen_json(OUT/"design.json",dict(original=signature(choices), context=signature(Path(__file__)),
                system=SYSTEM, method="Hold both available native buttons, the original position, model and system instruction "
                "fixed. Add where a ground pass through the keeper would continue relative to our posts. Grade only the "
                "decision at the coached moment. The eight-second replay outcomes used subsequent directional inputs."))
    paths = {int(Path(p).stem[6:]):Path(p) for p in read(FIXTURES)["fixtures"]}
    records = []
    for r in read(choices):
        path = paths[r["seed"]]
        game = verified_game(path.parent,r["seed"])
        t = r["tick"]
        original = game["decisions"][t]["reply"]
        phase, text, alternate = offer(game,t,original)
        check(text==r["observation"] and phase==r["phase"] and alternate==r["alternative"],"Different original offer")
        extra = describe(game["decisions"][t]["state"])
        check(bool(extra),"The keeper route has no projected crossing")
        cache = cached_player(path.parent)
        try:
            check(cache.choose(text,SYSTEM)==r["choice"],"Different original hosted response")
            chosen = cache.choose(extra+text,SYSTEM)
            check(chosen in (original,alternate),"Unlisted keeper-outlet button")
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        records.append(dict(seed=r["seed"],tick=t,phase=phase,original_choice=r["choice"],choice=chosen,
                            outfield_choice=alternate,extra=extra))
    save(OUT/"results.json",records)
    print(records,flush=True)


if __name__=="__main__":
    main()
