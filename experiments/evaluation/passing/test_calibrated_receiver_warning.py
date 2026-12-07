"""Score Inkling's interception-aware briefing on the same native branches as the switch test."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from evaluate_incoming_receiver_switch import METRICS, OUT as SOURCE, PARENT
from hard_evals import check, read, signature, verified_game
from incoming_receiver_switch import SHAPE, incoming, offer
from match_store import save
from receiver_interception_risk import estimate, inputs
from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX
from shot_preparation import metres
from switch_recipient_forecast import probabilities
from test_counterattack_outlet_context import cached_player


OUT = SOURCE / "calibrated-switch"
SYSTEM = SHAPE.removesuffix(MENU_SUFFIX) + BALANCED_SUFFIX


def context(rows, t, cfg, model):
    s = rows[t]["state"]
    key = rows[t]["reply"]
    pred = incoming(rows[t-1]["state"], s, cfg)
    menus = offer(s, key, pred)
    check(menus is not None, "No live switch opportunity")
    chance = estimate(inputs(s,pred),model)
    # The remaining probability includes another opponent, our team and no controlled touch.
    _, options = menus[0].split("You control @ ", 1)
    text = (f"Their #{pred['index']-11} may receive in {pred['eta']/10:.1f} s, "
            f"{54.4+pred['target'][0]:.0f} m from our goal line. Accounting for players who can intercept, "
            f"the chance this opponent actually controls the ball next is {chance:.0%}. You control @ " + options)
    return text, chance


def handoff_context(rows, t, cfg, completion_model, assignment_model):
    s = rows[t]["state"]
    pred = incoming(rows[t-1]["state"],s,cfg)
    runner = pred["index"]-11
    position = metres(s["theirs"][runner])
    gaps = {j:dist(metres(p),position) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j}
    marker = min(gaps,key=gaps.get)
    chances = probabilities(s,assignment_model)
    top = max(chances,key=chances.get)
    text, _ = context(rows,t,cfg,completion_model)
    prefix, options = text.rsplit(". ",1)
    distance = dist(metres(s["ours"][top]),position)
    detail = (f" A switch most likely gives you #{top} ({chances[top]:.0%}), currently {distance:.1f} m "
              f"from their #{runner}. The chance of receiving our closest marker #{marker} is {chances[marker]:.0%}. ")
    return prefix+"."+detail+options, chances[marker]


def main(handoff=False):
    model_file = SOURCE/"interception-risk/model.json"
    model = read(model_file)
    check(read(SOURCE/"interception-risk/decision.json")["advance"], "Forecast missed the held gate")
    out = SOURCE/"show-switch-assignment" if handoff else OUT
    out.mkdir(exist_ok=True)
    design=dict(base=signature(SOURCE/"design.json"),model=signature(model_file),
        method="Same preselected two native buttons and eight-second continuations. Give Inkling the calibrated "
        "chance that the named opponent actually receives. Compare always showing this probability with only "
        "asking for a switch above the frozen 65% cut. On public pick among those meeting the original replay "
        "gate by goals conceded, goal difference and regains. Apply the identical gate on separate matches.")
    assignment = None
    threshold = model["cut"]
    if handoff:
        design["method"] = ("Show both the calibrated opponent receipt and the likely native switch assignment "
            "from the visible state. Compare always showing it with only asking when switch has at least "
            "65% predicted probability of selecting the closest marker. Apply the same two replay gates independently.")
        folder = SOURCE/"native-handoff-forecast"
        frozen_json(out/"plan.json",design)
        while not (folder/"decision.json").exists():
            sleep(8)
        if not read(folder/"decision.json")["advance"]:
            save(out/"decision.json",dict(advance=False,reason="Assignment forecast missed its held gate"))
            return
        assignment=read(folder/"model.json")
        design["assignment"]=signature(folder/"model.json")
        threshold=.65
    frozen_json(out/"design.json",design)
    reports = {}
    selected = None
    for phase in ("public","separate"):
        paths = ([PARENT/f"screen-{i}/current"/f"match-{s}.json" for i,b in
                  enumerate(read(PARENT/"design.json")["screen"],1) for s in b] if phase=="public" else
                 [Path(p) for p in read(PARENT/"learned-goalward-exits/design.json")["fixtures"]["held"][:40]])
        cache = cached_player(paths[0].parent)
        dest = out/phase
        dest.mkdir(exist_ok=True)
        def play(path):
            seed = int(path.stem[6:])
            target = dest/path.name
            if target.exists():
                return read(target)
            game = verified_game(path.parent,seed)
            rows = game["decisions"]
            cases = read(SOURCE/"forecasts"/phase/path.name)["selected"]
            records = []
            for t in cases:
                cfg=game["features"]["defend_wide_delivery"]
                text,chance = handoff_context(rows,t,cfg,model,assignment) if handoff else context(rows,t,cfg,model)
                key = cache.choose(text,SYSTEM)
                check(key in ("w",rows[t]["reply"]), "Unexpected hosted choice")
                records.append(dict(seed=seed,tick=t,key=key,above_cut=chance>=threshold,chance=chance,text=text))
            save(target,records)
            return records
        try:
            with ThreadPoolExecutor(3) as pool:
                choices = {(r["seed"],r["tick"]):r for v in pool.map(play,paths) for r in v}
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        # Both physical arms come from the same ongoing native experiment, including when Inkling keeps its button.
        while not (SOURCE/"replay-results.json").is_file() or phase not in read(SOURCE/"replay-results.json"):
            sleep(8)
        original = read(SOURCE/"replay-results.json")[phase]
        native = {(r["seed"],r["tick"]):r for f in (SOURCE/phase).glob("seed-*.json") for r in read(f)["records"]}
        check(choices.keys()==native.keys() and len(native)==original["positions"],"Unmatched native branches")
        by_arm = {}
        for name in ("show_probability","confident_only"):
            totals = Counter()
            for key,r in choices.items():
                n = native[key]
                k = r["key"] if name=="show_probability" or r["above_cut"] else n["choices"]["usual"]
                totals["switches"] += int(k=="w")
                totals.update({m:n["arms"][k]["outcomes"][m] for m in METRICS})
            by_arm[name] = dict(totals)
        base = original["groups"]["usual"]
        def passes(v):
            return (v["switches"]>=5 and v["goals_against"]<=base["goals_against"] and
                    v["goals_for"]-v["goals_against"]>=base["goals_for"]-base["goals_against"] and
                    (v["goals_against"]<base["goals_against"] or
                     (v["stable_regain_by_8s"]>base["stable_regain_by_8s"] and v["their_box_entry"]<=base["their_box_entry"])))
        reports[phase] = dict(positions=len(native), usual=base, candidates=by_arm)
        save(out/"results.json",reports)
        print(phase, reports[phase],flush=True)
        if phase=="public":
            allowed = [k for k,v in by_arm.items() if passes(v)]
            selected = min(allowed,key=lambda k:(by_arm[k]["goals_against"],-by_arm[k]["goals_for"],
                                                  -by_arm[k]["stable_regain_by_8s"])) if allowed else None
            frozen_json(out/"selected.json",dict(prompt=selected))
        else:
            save(out/"decision.json",dict(prompt=selected,advance=bool(selected and passes(by_arm[selected]))))


if __name__ == "__main__":
    main("--handoff" in sys.argv[1:])
