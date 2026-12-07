"""Test what a 30-second passing forecast actually changes at identical Hard match positions."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from audit_short_pass_aim import observer
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check, read, signature
from identify_vulnerable_outlet_passes import BUTTONS, eligible, observations, outcome
from learn_pass_value_from_the_position_after_two_seconds import OUT as MODEL, RISK, WINDOW, view
from match_store import save
from offside_attempt import initial_request
from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from replay_box_entry_choices import fixtures
from replay_hard_game_choices import measures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT
from test_counterattack_outlet_context import cached_player
from value_both_ends_of_an_own_half_pass import cover, expected, vectors


OUT = MODEL / "same-position-pass-replays"
SYSTEM = ("You control @ and attack the right goal. Choose a pass using the current aim. "
          "Weigh the room at the receiver, interception risk and the likely attack after the pass. "
          "Choose one shown button." + MENU_SUFFIX)
FUNCTION = {"p": 4, "l": 5, "h": 6}


@lru_cache(maxsize=1)
def models():
    return read(RISK / "estimates.json")["passing"], read(MODEL / "models.json")["heads"]["continuation"]


def choices(rows, t):
    s = rows[t]["state"]
    usual = rows[t]["reply"]
    aim = held_key(s)
    if not eligible(s, usual) or aim not in UNIT or not initial_request(rows, t):
        return
    risk, heads = models()
    options = {}
    for k in BUTTONS:
        target = route(s, aim, k)
        if not target or target["offside"] or k != "p" and (UNIT[aim][0] < .1 or target["gain"] < 2):
            continue
        x = observations(rows, t, k)
        if x is None:
            continue
        base = vectors(np.array([x]), np.array([cover(s)]), risk)["both_ends"]
        z = np.column_stack((base, [view(s)]))
        gf, ga = (float(expected(z, h, 1.)[0]) for h in heads)
        options[k] = dict(target, gf=gf, ga=ga, net=gf-ga)
    if usual not in options or len(options) < 2:
        return
    top = max(options, key=lambda k: options[k]["net"])
    if options[top]["net"] - options[usual]["net"] < .01:
        return
    # Compare the same two passes and vary the estimates alone. Order depends only on the current state.
    pair = sorted((usual, top), reverse=bool((s["steps_left"] + s["active"]) % 2))
    intro = (f"@ #{s['active']} in our half, aiming {KEY_TO_ACTION[aim].replace('_', ' ')}. "
             f"Score {s['score'][0]}-{s['score'][1]}. Likely receivers with this aim. ")
    basic = []
    valued = []
    for k in pair:
        a = options[k]
        detail = (f"{k}={KEY_TO_ACTION[k].replace('_', ' ')} to #{a['shirt']}, {a['gain']:+.0f} m upfield, "
                  f"nearest rival {a['lane']:.0f} m from path and {a['room']:.0f} m from receiver")
        basic.append(detail)
        valued.append(detail + f", our goals {100*a['gf']:.1f}, their goals {100*a['ga']:.1f}, net {100*a['net']:+.1f}")
    explanation = "Estimates are goals in the next 30 seconds per 100 similar decisions. "
    return intro + " | ".join(basic), intro + explanation + " | ".join(valued), dict(
        options=pair, routes={k: options[k] for k in pair}, top=top, passer=s["active"], aim=aim)


def cases(game):
    rows = game["decisions"]
    for t in range(len(rows) - WINDOW):
        if (menu := choices(rows, t)) is not None:
            yield (t, "open-play pass", *menu)
            return


def outcomes(future, initial):
    result, delay = outcome(initial, future)
    return dict(measures(future, initial), loss=result == "loss", receipt=result == "receipt")


def play(path, group):
    api = observer()
    from football_loop import state
    def verify(env, fs, keys, ids, buttons, future, tag):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "touches"
            initial = state(env.unwrapped.observation()[0], 12, fs)
            check(api.football_audit_open(bytes(log)) == 0, "Opening the pass contact log failed")
            try:
                for age, (k, wanted) in enumerate(zip(buttons, future, strict=True)):
                    api.football_audit_step(age)
                    raw = env.step(ids[keys[k]])[0][0]
                    check(state(raw, 12, fs) == wanted, "Thirty-second action replay differs")
            finally:
                api.football_audit_open(None)
            contacts = physical_log(log.read_text().splitlines())
        first = buttons[0]
        end = next((i for i, z in enumerate(future, 1) if z["mode"] != "normal" or z["score"] != initial["score"]), WINDOW)
        other_request = next((i for i, k in enumerate(buttons[1:], 1) if k in ("p","l","h","s") and k != first), 16)
        for i, c in enumerate(contacts):
            if c["tick"] >= min(end, other_request, 16) or (c["team"], c["shirt"]) != (0, tag["passer"]):
                break
            if c["kind"] != 0 or c["action"] not in (4,5,6,7,8):
                continue
            if c["action"] != FUNCTION[first]:
                break
            later = next((q for q in contacts[i+1:] if (q["team"],q["shirt"]) != (0,tag["passer"])
                          and q["tick"] < min(end,c["tick"]+41)), None)
            predicted = tag["routes"][first]["shirt"]
            return dict(released=True, kick_tick=c["tick"], target=c["target"], predicted=predicted,
                        predicted_target=c["target"] == predicted, first_touch=later)
        return dict(released=False)
    replay_menus(path, group, OUT, cases, (SYSTEM,SYSTEM), outcomes,
                 extra_buttons=lambda tag: {"forecast":tag["top"]}, horizon=WINDOW, verify_arm=verify)


def main():
    check(read(MODEL / "decision.json")["test_paired_actions"], "Thirty-second forecast failed held-out tests")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT / "design.json", dict(code=signature(Path(__file__)), forecast=signature(MODEL / "models.json"),
        method="Take the first eligible pass per Hard fixture, with thirty seconds left, a held direction, two "
        "projected onside passes, and predicted gain of at least .01 net goals. Exclude long or high passes "
        "backward. Present the usual pass and the highest estimated pass in identical order and geometry, "
        "with or without separate 30s goal estimates. Replay both from the same native state and let Inkling "
        "play all subsequent buttons normally, including after stoppages. Record the physical kick and actual "
        "target when attributable. The forecast-only arm is diagnostic. Advance the valued prompt if it changes "
        "choices versus geometry in each group, scores at least as many net goals in each group as both "
        "usual and geometry, strictly more pooled versus each, and concedes no more in either group."))
    reports = []
    for group in ("public", "archived"):
        paths = fixtures()[group]
        cache = cached_player(paths[0].parent)
        try:
            rs = collect(paths, group, cache, OUT, __file__)
        finally:
            cache.db.close()
            for client in cache.specialists.values():
                client.db.close()
        totals = {k: Counter() for k in ("usual","basic","valued","forecast")}
        for e in rs:
            for k, c in totals.items():
                first = e["choices"][k]
                arm = e["arms"][first]
                check(len(arm["buttons"]) == WINDOW, "Truncated pass replay")
                c.update(arm["outcomes"])
                c.update(released=arm["contact"]["released"], matched_target=bool(arm["contact"].get("predicted_target")),
                         changed=first != e["choices"]["usual"])
        report = dict(matches=len(paths), positions=len(rs), changed_by_value=sum(
            e["choices"]["basic"] != e["choices"]["valued"] for e in rs), totals=totals)
        reports.append(report)
        save(OUT / (group+"-report.json"), report)
        print(group, report, flush=True)
    def net(c):
        return c["goals_for"] - c["goals_against"]
    passed = all(r["changed_by_value"] for r in reports)
    for other in ("usual", "basic"):
        changes = [(r["totals"]["valued"], r["totals"][other]) for r in reports]
        passed &= all(net(a) >= net(b) and a["goals_against"] <= b["goals_against"] for a,b in changes)
        passed &= sum(net(a)-net(b) for a,b in changes) > 0
    save(OUT / "decision.json", dict(advance=bool(passed)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        play(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
