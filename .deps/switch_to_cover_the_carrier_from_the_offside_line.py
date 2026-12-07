"""Test a single handover from the deepest defender when another shirt can close the carrier."""
from collections import Counter
from functools import lru_cache
from math import dist
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from defensive_switch import SWITCH_RULES
from demonstration_scout import weights
from hard_evals import check, read, signature
from learn_switch_target import OUT as FORECAST
from let_inkling_set_the_defensive_line import outcomes as line_outcomes
from match_store import save
from opponent_receiver import probabilities
from phase_controls import keys_for, options, prompt_keys
from player_context import ROLES
from pressure_controls import PRESSURE_RULES
from read_our_defensive_offside_line import OUT as LINE, openings, read_line
from replay_box_entry_choices import fixtures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import MENU_SUFFIX, displayed_keys
from short_pass_projection import projected
from shot_preparation import metres
from switch_forecast import encode
from test_counterattack_outlet_context import cached_player


OUT = LINE / "switch-to-the-closer-defender"
SYSTEM = ("You defend the left goal. Consider letting another outfielder close the carrier while the deepest "
          "defender stays in the back line. Players keep moving when control changes. "
          + SWITCH_RULES + " " + PRESSURE_RULES + MENU_SUFFIX)


@lru_cache(maxsize=1)
def model():
    spec = read(FORECAST / "model.json")
    return weights(spec["path"], spec["sha256"])


def offer(rows, t, info):
    s = rows[t]["state"]
    current = rows[t]["reply"]
    if current == "w" or current not in prompt_keys(SYSTEM):
        return
    history = rows[max(0,t-12):t]
    if any(r["reply"] == "w" for r in history[-6:]):
        return
    n = s["active"]
    p = probabilities(*encode(s, history), model())
    dest = int(p.argmax())
    if dest in (0,n) or float(p[dest]) < .8:
        return
    target = projected(s, "theirs", info["carrier"], 3)
    before, after = [dist(projected(s, "ours", j, 3), target) for j in (n,dest)]
    if before - after < 2:
        return
    common = (f"@ #{n} is the deepest outfielder. Their #{info['carrier']} carries the ball and "
              f"their #{info['runner']} is onside behind the next defender. ")
    named = (f"The game will likely select our #{dest} ({ROLES[s['ours_roles'][dest]]}). At present speeds "
             f"in 0.3 s, #{dest} will be {after:.1f} m from the carrier and #{n} will be {before:.1f} m away. "
             f"#{n} is {info['gap_to_runner']:.1f} m from the runner. ")
    displayed = {current:f"{current}={prompt_keys(SYSTEM)[current].replace('_',' ')} with #{n}",
                 "w":"w=request a defender switch; the previous defender continues under team control"}
    order = sorted(displayed, reverse=bool((s["steps_left"]+n)%2))
    menu = " | ".join(displayed[k] for k in order)
    text = common + named + menu
    check(set(displayed_keys(text, prompt_keys(SYSTEM))) == set(order), "Different native actions in switch prompt")
    return common + menu, text, dict(options=order, usual=current, predicted=dest, probability=float(p[dest]),
                                     old=n, runner=info["runner"], carrier=info["carrier"])


def cases(game):
    check("w" in keys_for(*options(game["features"])), "Switch unavailable in this fixture")
    rows = game["decisions"]
    for t, info in openings(rows):
        if (menu := offer(rows,t,info)) is not None:
            yield t,"deeper defender covers the runner",*menu


def observe_switch(env, snapshot, initial, features, keys, ids, tag):
    from football_loop import state
    result = {}
    for label,key in (("ordinary",tag["usual"]),("requested","w")):
        env.set_state(snapshot)
        s = state(env.step(ids[keys[key]])[0][0], 12, features)
        n = s["active"]
        result[label] = dict(active=n, to_carrier=dist(metres(s["ours"][n]),metres(s["theirs"][tag["carrier"]])),
                             gain_control=s["possession"][0]==0)
    return result


def measure(future, initial):
    a = read_line(initial)
    old, runner = a["defender"], a["runner"]
    # Marking is meaningful only while the same opponent has the ball and the named runner stays active.
    following = []
    for s in future[:10]:
        if s["mode"] != "normal" or s["score"] != initial["score"] or s["possession"] != initial["possession"]:
            break
        following.append(s)
    return dict(line_outcomes(future,initial), initial_control_changes=future[0]["active"]!=old,
                tracking_frames=len(following), goal_side_frames=sum(
                    s["ours"][old][0] <= s["theirs"][runner][0] for s in following))


def main():
    OUT.mkdir(exist_ok=True)
    groups = fixtures()
    fore = read(FORECAST / "design.json")
    trained = set(fore["training"] + fore["tuning"])
    check(not trained.intersection(int(p.stem[6:]) for group in ("public","archived") for p in groups[group]),
          "Switch destination model saw evaluation matches")
    frozen_json(OUT / "design.json", dict(code=signature(Path(__file__)),model=signature(FORECAST/"model.json"),
        method="From prior disjoint offside-line openings, retain states where a frozen switch predictor "
        "assigns at least 80% to another outfielder at least 2 m closer to the projected carrier at 0.3 s. "
        "Exclude requests to switch in the preceding 0.6 s. Compare the usual button, a two-action prompt, "
        "and the same prompt identifying the predicted defender and distances. Replay the switch and usual "
        "first step to check whether the button itself changes control and which shirt actually gets it. "
        "Include a diagnostic switch at every retained state. Inkling chooses all subsequent actions. "
        "Require at least 75% correct named assignments in each group, a causal switch in each, changes "
        "from usual in both, no more goals against or reduced goal difference in either, and more recoveries "
        "or fewer goals against pooled than both ordinary play and the unnamed menu."))
    reports = []
    for group in ("public","archived"):
        paths = groups[group]
        cache = cached_player(paths[0].parent)
        try:
            rs = collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for client in cache.specialists.values():
                client.db.close()
        totals = {k:Counter() for k in ("usual","basic","valued","always_switch")}
        verified = Counter()
        for e in rs:
            audit, tag = e["audit"], e["tag"]
            requested, normal = audit["requested"]["active"], audit["ordinary"]["active"]
            verified.update(cases=1, correct=requested==tag["predicted"], changed_by_button=requested!=normal,
                            actual_closer=audit["requested"]["to_carrier"]<audit["ordinary"]["to_carrier"])
            for arm,c in totals.items():
                k=e["choices"][arm]
                c.update(e["arms"][k]["outcomes"])
                c.update(switched=k=="w", switched_to_prediction=k=="w" and requested==tag["predicted"])
        report = dict(matches=len(paths), measurement=verified, totals=totals)
        save(OUT/(group+"-report.json"),report)
        reports.append(report)
        print(group,dict(verified),{k:(v["switched"],v["live_goals_against"],v["regain"]) for k,v in totals.items()},flush=True)
    passed = all(r["measurement"]["cases"]>0 and r["measurement"]["correct"]>=.75*r["measurement"]["cases"]
                 and r["measurement"]["changed_by_button"]>0 and r["totals"]["valued"]["switched"]>0 for r in reports)
    for ref in ("usual","basic"):
        delta = [{k:r["totals"]["valued"][k]-r["totals"][ref][k] for k in ("live_goals_for","live_goals_against","regain")}
                 for r in reports]
        passed &= all(d["live_goals_against"]<=0 and d["live_goals_for"]>=d["live_goals_against"] for d in delta)
        passed &= sum(d["live_goals_against"] for d in delta)<0 or sum(d["regain"] for d in delta)>0
    save(OUT/"decision.json",dict(advance=bool(passed)))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),measure,
                     audit_opening=observe_switch,extra_buttons={"always_switch":"w"})
    else:
        main()
