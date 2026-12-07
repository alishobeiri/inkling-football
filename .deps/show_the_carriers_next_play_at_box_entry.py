"""Ablate the shot/pass forecast in otherwise identical hosted choices at box entry."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from compare_outcomes_for_box_carries import report
from defend_the_ball_carrier_at_the_box import opening, options
from forecast_shot_or_pass_before_box_entry import OUT as FORECAST, predict
from hard_danger_receipt_evals import WINDOW
from hard_evals import check, read, signature, verified_game
from match_store import save
from phase_controls import keys_for
from replay_box_entry_choices import OUT as PAIRS, fixtures
from sampling_protocol import BALANCED_SUFFIX
from shot_preparation import facts
from test_counterattack_outlet_context import cached_player
from test_press_or_switch_on_carries import position


OUT = PAIRS / "forecast-in-the-box-menu"
SYSTEM = ("You defend the left goal with the outfielder marked @. Their carrier is approaching our box. "
          "Choose the immediate input that best protects our goal and gives us a chance to win possession. "
          "Moving cuts the path between carrier and goal. Switching changes the controlled defender to the "
          "game's choice. Use the available evidence to choose a single listed input." + BALANCED_SUFFIX)
NAMES = keys_for(True, True, True)


def menu(s, key):
    buttons = options(s, key)
    candidates = {}
    descriptions = {"usual": "continue " + NAMES[key].replace("_", " "),
                    "cover": "move " + NAMES[buttons["cover"]].replace("_", " ") + " into the shooting lane",
                    "switch": "switch defender"}
    for arm in ("usual", "cover", "switch"):
        candidates.setdefault(buttons[arm], arm)
    scene = position(s)
    # Bind tokens independently of the forecast and outcomes; keep the binding identical in both arms.
    arms = sorted(candidates.values(), key=lambda a: sha256((scene+" "+a).encode()).digest())
    labels = {str(i): arm for i, arm in enumerate(arms, 1)}
    return scene, labels, " | ".join(k+"="+descriptions[v] for k,v in labels.items())


def wording(probs):
    other, pass_, shot = probs
    return (f" Over the next 1.2 seconds the carrier has an estimated {shot:.0%} chance of a shot, "
            f"{pass_:.0%} chance of a pass and {other:.0%} chance of another outcome.")


def collect(path, group, model, cache):
    dest = OUT/group/path.name
    source = signature(path)
    if dest.is_file():
        packet = read(dest)
        check(packet["source"] == source, "Box menu source changed")
        return packet
    game = verified_game(path.parent, int(path.stem[6:]))
    rows = game["decisions"]
    memory, decisions = {}, []
    for t, row in enumerate(rows[:len(rows)-WINDOW+1]):
        s, key = row["state"], row["reply"]
        if not opening(memory,t,s):
            continue
        x = facts(rows,t)
        plain = informed = "usual"
        evidence = None
        if x is not None:
            scene, labels, actions = menu(s,key)
            evidence = predict(x,model)
            if len(labels)>1:
                plain = labels[cache.choose(scene+" "+actions,SYSTEM)]
                informed = labels[cache.choose(scene+wording(evidence)+" "+actions,SYSTEM)]
        decisions.append(dict(tick=t, key=key, odds=evidence, plain=plain, informed=informed))
    packet = dict(source=source, seed=game["seed"], cases=decisions)
    save(dest,packet)
    return packet


def score(group, paths, results):
    rows, plain, informed = [], [], []
    for path, packet in zip(paths,results,strict=True):
        native = read(PAIRS/group/path.name)
        check(native["hashes"]["match"] == packet["source"], "Different native replay")
        for e, decision in zip(native["events"],packet["cases"],strict=True):
            check(e["tick"] == decision["tick"] and e["buttons"]["usual"] == decision["key"],
                  "Mismatched box-entry action")
            rows.append(e)
            plain.append(decision["plain"])
            informed.append(decision["informed"])
    # Compare two responsive choices on exactly the same native five-second branches.
    ablation = [dict(arms={"usual":e["arms"][p],"change":e["arms"][q]})
                for e,p,q in zip(rows,plain,informed,strict=True)]
    direct = report(ablation,["change" if p!=q else "usual" for p,q in zip(plain,informed,strict=True)])
    return dict(plain=report(rows,plain),informed=report(rows,informed),effect_of_numbers=direct)


def main():
    paths = fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),forecast=signature(FORECAST/"model.json"),
        games=signature(PAIRS/"design.json"),system=SYSTEM,method="One hosted decision per box-entry alert. Use "
        "identical token bindings and balanced presentation order for both prompts. Add only the predicted shot, "
        "pass and other probabilities. Keep the existing input outside forecast coverage. Before full matches, "
        "require fewer five-second concessions, preserved goals scored and secure regains, and three changed "
        "decisions versus both the plain menu and incumbent on each of 40 public and 60 separate Hard fixtures."))
    for group in ("public","archived"):
        gate = FORECAST/(group+"-result.json")
        while not gate.is_file():
            sleep(4)
        if not read(gate)["passed"]:
            save(OUT/"decision.json",dict(advance=False,reason="Physical forecast missed its accuracy target",group=group))
            return
    model = read(FORECAST/"model.json")
    passed = True
    for group in ("public","archived"):
        (OUT/group).mkdir(exist_ok=True)
        cache = cached_player(paths[group][0].parent)
        try:
            with ThreadPoolExecutor(3) as pool:
                results = list(pool.map(lambda p: collect(p,group,model,cache),paths[group]))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        metrics = score(group,paths[group],results)
        save(OUT/(group+"-result.json"),metrics)
        passed &= metrics["effect_of_numbers"]["passed"] and metrics["informed"]["passed"]
        print(group,metrics,flush=True)
    save(OUT/"decision.json",dict(advance=passed))


if __name__ == "__main__":
    main()
