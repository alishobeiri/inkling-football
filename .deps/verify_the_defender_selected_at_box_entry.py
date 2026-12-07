"""Which defender does the switch actually select when pressing and switching yield different goals?"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import WINDOW,metrics
from hard_evals import check,read,signature,verified_game
from hard_receiver_defense_evals import marking
from match_store import save
from replay_box_entry_choices import OUT as NATIVE,fixtures


OUT = NATIVE/"press-or-switch"/"actual-handoffs"


def inspect(item):
    from football_loop import state
    path, cases = item
    dest = OUT/path.name
    seed = int(path.stem[6:])
    stamp = signature(path)
    if dest.exists():
        result = read(dest)
        check(result["source"]==stamp,"Different public fixture")
        return result
    g = verified_game(path.parent,seed)
    rows = g["decisions"]
    fs = dict(g["features"],pressure=True)
    by_tick = {c["tick"]:c for c in cases}
    results = []
    with simulator_slot():
        env,keys,ids = setup(dict(g,features=fs),path)
        try:
            raw = env.reset()[0]
            for t in range(max(by_tick)+1):
                if t in by_tick:
                    e = by_tick[t]
                    s = rows[t]["state"]
                    check(state(raw,g["view"],fs)==s,"Different carrier at box entry")
                    who = e["carrier"]
                    snapshot = env.get_state()
                    before = marking(s,who)
                    arms = {}
                    for arm in ("switch","controlled_press"):
                        env.set_state(snapshot)
                        buttons = [r["reply"] for r in rows[t:t+WINDOW]]
                        b = e["buttons"][arm]
                        if b!=buttons[0] and arm=="controlled_press":
                            buttons[4] = "C"
                        buttons[0] = b
                        future = [state(env.step(ids[keys[k]])[0][0],g["view"],fs) for k in buttons]
                        m = metrics(s,future)
                        check(all(m[k]==e["arms"][arm][k] for k in m),"Different five-second native outcome")
                        first = future[0]
                        arms[arm] = dict(**m,after=marking(first,who),pressure_held="pressure" in first["sticky"],
                              runner_still_on_ball=first["possession"]==[1,who])
                    env.set_state(snapshot)
                    results.append(dict(tick=t,carrier=who,before=before,arms=arms))
                raw = env.step(ids[rows[t]["action"]])[0][0]
        finally:
            env.close()
    result = dict(seed=seed,source=stamp,events=results)
    save(dest,result)
    return result


def main():
    paths = fixtures()["public"]
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),source=signature(NATIVE/"design.json"),
            fixtures=list(map(str,paths)),method="Select every public carry warning for which pressing and switching "
            "had different five-second goals against. Verify the native outcomes and record the selected shirt, "
            "the nearest defender and the pressure state on the first tick. Use these outcome-selected cases for diagnosis."))
    jobs = []
    for path in paths:
        source = read(NATIVE/"public"/path.name)
        check(source["hashes"]["match"]==signature(path),"Different source of carry replay")
        rows = [r for r in source["events"] if r["arms"]["switch"]["conceded"]!=r["arms"]["controlled_press"]["conceded"]]
        if rows:
            jobs.append((path,rows))
    # Put the rarer switch-saving cases first.
    jobs.sort(key=lambda item:not any(not e["arms"]["switch"]["conceded"] for e in item[1]))
    with ProcessPoolExecutor(2) as pool:
        cases = [dict(seed=g["seed"],**e) for g in pool.map(inspect,jobs) for e in g["events"]]
    counts = {}
    for e in cases:
        switch, press = (e["arms"][arm] for arm in ("switch","controlled_press"))
        arm = "press" if switch["conceded"] else "switch"
        before,after = e["before"],switch["after"]
        c = counts.setdefault(arm,Counter())
        c.update(cases=1,changes_shirt=int(before["controlled"]!=after["controlled"]),
                 changes_relative_to_press=int(after["controlled"]!=press["after"]["controlled"]),
                 originally_nearest=int(before["controlled"]==before["nearest_outfielder"]),
                 selected_original_nearest=int(after["controlled"]==before["nearest_outfielder"]),
                 press_held_next_tick=int(press["pressure_held"]))
    save(OUT/"results.json",dict(when_safer=counts,cases=cases))
    print(counts,flush=True)


if __name__=="__main__":
    main()
