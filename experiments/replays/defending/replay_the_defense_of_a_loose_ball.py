"""Replay alternative outfield actions and compare Inkling's choices on loose balls near goal."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from math import dist
from pathlib import Path
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from defensive_switch import SWITCH_RULES
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import metrics
from hard_evals import check, read, signature, verified_game
from match_store import save
from measure_first_time_shot_warnings import OUT as WARNING
from phase_controls import keys_for
from read_a_possible_first_time_shot import actions, opening
from replay_box_entry_choices import fixtures
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import M
from test_counterattack_outlet_context import cached_player


OUT = WARNING / "paired-defensive-actions"
HORIZON = 50
SYSTEM = ("You control the footballer marked @ and defend the left goal. A loose ball can be shot first time. "
          "Read who can reach its path and who covers the shot if the receiver gets there first. "
          "Check whether a teammate already contests the ball before moving or switching. " + SWITCH_RULES + BALANCED_SUFFIX)


def opportunities(rows):
    memory, next_tick = {}, 0
    for tick,row in enumerate(rows[:len(rows)-HORIZON+1]):
        warning = opening(memory,tick,row["state"])
        if warning is not None and tick >= next_tick:
            yield tick, warning
            next_tick = tick+HORIZON


def text_and_menu(s, usual, w):
    buttons = actions(s,usual,w)
    labels = dict(usual="continue "+keys_for(False,True)[usual].replace("_"," "),
                  intercept="move toward the projected loose ball", screen="move goal-side of the possible shot",
                  switch="ask the game to change the controlled defender")
    menu = {}
    for arm,button in buttons.items():
        menu.setdefault(button,arm)
    spot = w["point"]
    actor = s["active"]
    gap = dist(projected(s,"ours",actor,w["steps"]),spot)
    text = (f'Ball loose, height {s["ball"][2]:.1f} m. In {w["steps"]/10:.1f} s, at current speeds, '
            f'the ball projects {M+spot[0]:.1f} m from our goal line and {abs(spot[1]):.1f} m from centre. '
            f'Their #{w["receiver"]} projects {w["their_gap"]:.1f} m from that spot, @ #{actor} {gap:.1f} m, '
            f'and our nearest player #{w["nearest"]} {w["our_gap"]:.1f} m. ')
    return text+" | ".join(f'{b}={labels[arm]}' for b,arm in menu.items()), menu


def simulate(job):
    from football_loop import state
    group,path = job
    dest = OUT/group/path.name
    trace = signature(path)
    if dest.exists():
        result=read(dest)
        check(result["trace"]==trace,"Changed source match")
        return result
    g = verified_game(path.parent,int(path.stem[6:]))
    rows = g["decisions"]
    states = [r["state"] for r in rows]+[g["final_state"]]
    starts = dict(opportunities(rows))
    cases = []
    if starts:
        with simulator_slot():
            env,keys,ids = setup(g,path)
            try:
                raw = env.reset()[0]
                for t in range(max(starts)+1):
                    if t in starts:
                        initial = states[t]
                        check(state(raw,g["view"],g["features"])==initial,"Different loose ball before input")
                        snap = env.get_state()
                        controls=[r["reply"] for r in rows[t:t+HORIZON]]
                        text, menu = text_and_menu(initial,controls[0],starts[t])
                        arms = {}
                        for button, arm in menu.items():
                            buttons = [button,*controls[1:]]
                            runs = []
                            for _ in range(1 if arm=="usual" else 2):
                                env.set_state(snap)
                                runs.append([state(env.step(ids[keys[k]])[0][0],g["view"],g["features"]) for k in buttons])
                            future = runs[-1]
                            check(future==(states[t+1:t+HORIZON+1] if arm=="usual" else runs[0]),
                                  "Loose-ball continuation does not reproduce")
                            arms[arm] = metrics(initial,future)
                        env.set_state(snap)
                        cases.append(dict(tick=t,menu=menu,observation=text,arms=arms))
                    raw = env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    record=dict(seed=g["seed"],trace=trace,cases=cases)
    save(dest,record)
    return record


def tally(cases, choices):
    c = Counter()
    for row,arm in zip(cases,choices,strict=True):
        a,v = row["arms"]["usual"],row["arms"][arm]
        c.update(alerts=1,changed=int(arm!="usual"),scored=int(v["scored"]),conceded=int(v["conceded"]),
                 saved=int(a["conceded"] and not v["conceded"]),introduced=int(v["conceded"] and not a["conceded"]),
                 regains=int(v["regain"] is not None))
    return c


def grade(groups):
    report={}
    for group,paths in groups.items():
        while not all((OUT/group/p.name).exists() for p in paths):
            sleep(15)
        cases = [c for p in paths for c in read(OUT/group/p.name)["cases"]]
        cache = cached_player(paths[0].parent)
        try:
            with ThreadPoolExecutor(3) as pool:
                picks = list(pool.map(lambda c:c["menu"][cache.choose(c["observation"],SYSTEM)],cases))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        a,b = tally(cases,["usual"]*len(cases)),tally(cases,picks)
        report[group]=dict(matches=len(paths),original=a,inkling=b,actions=Counter(picks),
                           passed=b["changed"]>=3 and b["scored"]>=a["scored"] and b["conceded"]<a["conceded"]
                           and b["regains"]>=a["regains"])
        save(OUT/(group+"-choices.json"),picks)
        save(OUT/"hosted-results.json",report)
        print(group,report[group],flush=True)


def main():
    groups={k:v for k,v in fixtures().items() if k in ("public","archived")}
    if sys.argv[1:]==["score"]:
        grade(groups)
        return
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json", dict(fixtures={k:list(map(str,v)) for k,v in groups.items()},
            evaluation=signature(Path(__file__)), cue=signature(Path(opening.__code__.co_filename)), system=SYSTEM,
            method="On each non-overlapping five-second loose-ball warning, compare ordinary play with an "
                   "intercept, covering the projected shot, and switching defender. Deduplicate identical buttons. "
                   "Reproduce all original states and each alternative twice, holding later inputs fixed. "
                   "Score Inkling's choices separately on the 40 public and 60 other archived fixtures."))
    with ProcessPoolExecutor(2) as pool:
        for group,ps in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            games = list(pool.map(simulate,[(group,p) for p in ps]))
            print(group,len(games),sum(len(g["cases"]) for g in games),"warnings",flush=True)


if __name__=="__main__":
    main()
