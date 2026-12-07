"""Fit one expected goal-difference score and test its receiver order on unseen matches."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np

from forecast_native_shots import fit
from match_store import load_match, save
from offside_attempt import initial_request
from outlet_value import conversion_input, destination_features, forecast, route_features
from passing_targets import held_key
from short_pass_projection import ranked_receivers
from replay_outlet_value import HORIZON, OUT, SOURCE, outcomes, paths
from trace_native_concessions import OUT as CONTACTS


def factual(job):
    stage, path, routed = job
    game = load_match(path)
    rows = game["decisions"]
    states = [r["state"] for r in rows] + [game["final_state"]]
    native = json.loads((CONTACTS/stage/path.name).read_text())["touches"]
    shots = [t for t in native if t["action"] == "shot" and t["type"] == "kicked"]
    result = []
    for i, r in enumerate(rows[:len(rows)-HORIZON+1]):
        if r["reply"] not in ("p", "h", "l") or not initial_request(rows, i):
            continue
        sequence = states[i:i+HORIZON+1]
        stop = next((j for j, s in enumerate(sequence) if s["score"] != sequence[0]["score"]), HORIZON)
        shot_rows = [["T", t["tick"]-i, 0, t["team"], 0, "8", "0"] for t in shots if i <= t["tick"] < i+stop]
        y = outcomes(sequence[:stop+1], shot_rows)
        s = sequence[0]
        vector = [s["ball"][0]*54.4]
        if routed:
            aim = held_key(s)
            if aim is None or r["reply"] == "h":
                continue
            shirt = ranked_receivers(s,aim,6,10)[0][1]
            vector += destination_features(s, dict(shirt=shirt,aim=aim))
        result.append([vector, y])
    return result


def read_game(job):
    stage, path, routed = job
    data = json.loads((OUT/stage/path.name.replace("match-", "seed-")).read_text())["records"]
    if stage.startswith("keeper_") and not routed:
        return [dict(seed=r["seed"], tick=r["tick"], options=[
            dict(x=a["features"], y={k:a[k] for k in ("score","concede","lose","progress")},
                 shirt=a["shirt"], aim=a["aim"], length=a["features"][3], progress=a["features"][2])
            for a in r["arms"]]) for r in data]
    game = load_match(path)
    if not stage.startswith("keeper_"):
        original = json.loads((SOURCE/stage/path.name.replace("match-", "seed-")).read_text())["records"]
        by_tick = {r["event"]["tick"]:r["event"] for r in original}
    cases = []
    for r in data:
        state = game["decisions"][r["tick"]]["state"]
        choices = []
        raw_opts = r["arms"] if stage.startswith("keeper_") else by_tick[r["tick"]]["options"]
        for a, opt in zip(r["arms"], raw_opts, strict=True):
            assert (opt["shirt"], opt["aim"]) == (a["shirt"], a["aim"])
            vector = route_features(state, opt)
            if routed:
                vector.extend(destination_features(state,opt))
            choices.append(dict(x=vector, shirt=a["shirt"], aim=a["aim"],
                                length=opt.get("length",vector[3]), progress=opt.get("progress",vector[2]), y=a))
        cases.append(dict(seed=r["seed"], tick=r["tick"], options=choices))
    return cases


def load(stage, routed=False):
    dest = OUT/(stage+("-route-features.json" if routed else "-features.json"))
    if not dest.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:
            records = [r for batch in pool.map(read_game, [(stage,p,routed) for p in paths(stage)]) for r in batch]
        save(dest, records)
    return json.loads(dest.read_text())


def conversion_data(routed=False):
    dest = OUT/("historical-route-conversions.json" if routed else "historical-conversions.json")
    if not dest.exists():
        groups = ("training_early","training_later","official")
        jobs = [(s,p,routed) for s in groups for p in paths(s)]
        reserved = {p.name for s in ("development","confirmation","test_new","keeper_hold") for p in paths(s)}
        assert not reserved.intersection(p.name for _,p,_ in jobs)
        with ProcessPoolExecutor(max_workers=3) as pool:
            samples = [r for g in pool.map(factual,jobs) for r in g]
        save(dest, samples)
    return json.loads(dest.read_text())


def train(routed=False):
    stages = ("training_early","training_later","keeper_train")
    cases = [r for s in stages for r in load(s,routed)]
    opts = [o for r in cases for o in r["options"]]
    observed = conversion_data(routed)
    history = [(x if isinstance(x,list) else [x], y) for x,y in observed] + [(o["x"],o["y"]) for o in opts]
    def binary(samples, result):
        return fit(np.asarray([x for x,y in samples]), np.asarray([y[result] for x,y in samples],float))
    samples = [(o["x"],o["y"]) for o in opts]
    model = dict(lose=binary(samples,"lose"))
    for lost, name in ((True,"progress_lost"),(False,"progress_kept")):
        model[name] = binary([(x,y) for x,y in samples if bool(y["lose"])==lost], "progress")
    model["route_aware"] = routed
    samples = [(conversion_input(x,y["lose"],y["progress"],routed),y) for x,y in history]
    model["score"] = binary(samples,"score")
    model["concede_if_no_goal_for"] = binary([(x,y) for x,y in samples if not y["score"]],"concede")
    fs = [p.stem for s in stages for p in paths(s)]
    assert len(fs) == len(set(fs))
    save(OUT/("route-model.json" if routed else "receiver-model.json"),dict(model=model, training_matches=fs,
         historical_matches=[p.stem for s in ("training_early","training_later","official") for p in paths(s)],
         matched_trials=len(opts),historical_passes=len(observed),matched_positions=len(cases)))
    print("Fitted",len(opts),"matched alternatives and",len(observed),"historical pass decisions",flush=True)


def evaluate(stages, name, model_file="receiver-model.json"):
    spec = json.loads((OUT/model_file).read_text())
    model = spec["model"]
    seen = set(spec["training_matches"]+spec["historical_matches"])
    files = [p.stem for s in stages for p in paths(s)]
    assert not seen.intersection(files) and len(files)==len(set(files))
    cases = [r for s in stages for r in load(s,model.get("route_aware", False))]
    by_seed = defaultdict(list)
    predictions = []
    ordered = []
    for case in cases:
        opts = case["options"]
        pred = [forecast(o["x"],model) for o in opts]
        order = sorted(range(len(opts)),key=lambda j:(-pred[j]["value"],opts[j]["shirt"]))
        picks = dict(ranked=order[0], lowest=order[-1], safest=min(order,key=lambda j:pred[j]["lose"]),
                     nearest=min(order,key=lambda j:opts[j]["length"]), forward=max(order,key=lambda j:opts[j]["progress"]))
        by_seed[case["seed"]].append({k:opts[j]["y"] for k,j in picks.items()})
        predictions.extend((p,o["y"]) for p,o in zip(pred,opts))
        ordered.append(dict(seed=case["seed"],frame=case["tick"],receivers=[
            dict(rank=pos,shirt=opts[j]["shirt"],aim=opts[j]["aim"],
                 forecast={k:round(v,5) for k,v in pred[j].items()},
                 observed={k:opts[j]["y"][k] for k in ("score","concede","lose","progress")})
            for pos,j in enumerate(order,1)]))
    if not predictions:
        save(OUT/(name+".json"),dict(positions=0))
        return
    metrics = ("score","concede","lose","progress")
    sums = {k:{m:sum(r[k][m] for rs in by_seed.values() for r in rs) for m in metrics}
            for k in ("ranked","lowest","safest","nearest","forward")}
    for d in sums.values():
        d["net"] = d["score"]-d["concede"]
    keys = sorted(by_seed)
    sampled = np.random.default_rng(409).integers(0,len(keys),size=(4000,len(keys)))
    intervals = {}
    for k in ("lowest","safest","nearest","forward"):
        blocks = np.asarray([[sum(r["ranked"]["score"]-r["ranked"]["concede"]-r[k]["score"]+r[k]["concede"]
                                  for r in by_seed[seed]),len(by_seed[seed])] for seed in keys])
        take = blocks[sampled].sum(axis=1)
        intervals[k] = np.quantile(100*take[:,0]/take[:,1],[.025,.975]).tolist()
    rates = {m:dict(predicted=float(np.mean([p[m] for p,y in predictions])),
                    observed=float(np.mean([y[m] for p,y in predictions])),
                    brier=float(np.mean([(p[m]-y[m])**2 for p,y in predictions])))
             for m in metrics}
    result=dict(positions=len(cases),attempts=len(predictions),matches=len(keys),sums=sums,
                delta_per_100_interval=intervals,calibration=rates)
    save(OUT/(name+".json"),result)
    if name in ("held-out-result","keeper-result"):
        save(OUT/(name.replace("result","rankings")+".json"),ordered)
    print(name,len(cases),len(predictions),sums,intervals,flush=True)
    return result


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "conversions":
        print(len(conversion_data()))
    elif task == "train":
        train()
    elif task == "select":
        from compare_clean_defenses import frozen_json
        frozen_json(OUT/"route-comparison-design.json",dict(
            rule="Use only development matches to select between the progression/turnover model and a second model that includes the receiver's distance to goal, ground lane exposure near our goal and pass gain. Advance the second family only if its top ranked net goal count is at least as high and its sum of goal-for and goal-against Brier scores is lower. Test the selected model once on held-out outfield and goalkeeper positions."))
        train(routed=True)
        base = evaluate(["development"],"development-result")
        route = evaluate(["development"],"development-route-result","route-model.json")
        def error(result):
            return sum(result["calibration"][n]["brier"] for n in ("score","concede"))
        chosen = "route-model.json" if route["sums"]["ranked"]["net"] >= base["sums"]["ranked"]["net"] and error(route)<error(base) else "receiver-model.json"
        save(OUT/"selected-model.json",json.loads((OUT/chosen).read_text()))
        save(OUT/"selection.json",dict(chosen=chosen,base_error=error(base),route_error=error(route)))
        print("selected",chosen,flush=True)
    elif task == "validate":
        evaluate(["confirmation","test_new"],"held-out-result","selected-model.json")
        evaluate(["keeper_hold"],"keeper-result","selected-model.json")
    else:
        for s in sys.argv[1:]:
            print(s,len(load(s)),flush=True)
