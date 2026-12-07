"""Compare Inkling's first button on the same native defensive openings."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import sys

from branch_box_approach import CACHE, PARENT, ROOT, SCENARIO, cohort, groups
from check_duel_menus import fill, records
from defensive_switch import SWITCH_RULES
from duel_forecast import BOARD_GUIDE, GUIDE, briefing
from evaluate_inkling import DecisionCache
from match_store import load_match, save
from player_context import system_prompt
from sample_duel_motion import OUT, split
from sampling_protocol import MENU_SUFFIX

SYSTEM = system_prompt(12, SCENARIO, 1, GUIDE)+"\n"+SWITCH_RULES+MENU_SUFFIX
PLAIN = ("original_plain", "all_directions")
FORECAST = ("original_forecast", "expanded_forecast", "selective_forecast")


def measure(paths, group, config, cache, output=OUT):
    system = config["system"]
    states = []
    for path in paths:
        branches = records(path, group, merge=True)
        if branches:
            game = load_match(path)
            game["features"] = dict(game["features"], duel_forecast=config)
            states.extend((r, briefing(game, r["tick"])) for r in branches)
    queries = sorted({cue[0] for _, cue in states if cue})
    with ThreadPoolExecutor(max_workers=5) as pool:
        replies = dict(zip(queries, pool.map(lambda q:cache.choose(q, system), queries)))
    counts = Counter(matches=len(paths), positions=len(states))
    comparisons = []
    example = None
    for record, cue in states:
        key = record["observed"]
        if cue:
            key = replies[cue[0]]
            assert key in cue[1]
            counts.update(offered=1, changed=int(key!=record["observed"]), outside_original=int(key not in cue[2]))
            comparisons.append(dict(seed=record["seed"], tick=record["tick"], observed=record["observed"], chosen=key,
                                    menu=list(cue[1]), original_menu=list(cue[2]),
                                    parent_ga=record["outcomes"]["usual"]["ga"], ga=record["outcomes"][key]["ga"]))
            if example is None:
                example = [dict(role="system",content=system),dict(role="user",content=cue[0]),
                           dict(role="assistant",content=key)]
        difference = record["outcomes"]["usual"]["ga"]-record["outcomes"][key]["ga"]
        counts.update(prevented=max(0, difference), introduced=max(0, -difference))
        for prefix, outcome in (("parent_", record["outcomes"]["usual"]), ("", record["outcomes"][key])):
            for metric in ("ga", "gf", "original_attack_goal"):
                counts[prefix+metric] += outcome[metric]
            counts[prefix+"regains_3s"] += outcome["regain"] is not None and outcome["regain"] <= 30
    save(output/(group+"-"+config["style"]+"-choices.json"), comparisons)
    if example is not None:
        save(output/(group+"-"+config["style"]+"-example.json"), example)
    return dict(counts, buttons=dict(Counter(c["chosen"] for c in comparisons)))


def advances(a):
    return (a["changed"] >= 8 and a["ga"] < a["parent_ga"] and a["gf"] >= a["parent_gf"]
            and a["original_attack_goal"] <= a["parent_original_attack_goal"])


def test_boards(cache):
    from audit_running_balls import fixtures
    output = OUT/"close-up-map"
    output.mkdir(exist_ok=True)
    select = sorted(fixtures(), key=lambda p:int(p.stem.split("-")[-1]))[3::4]
    reserved = groups()["test"]
    assert len(select)==40 and not {p.name for p in select} & {p.name for p in split()["select"]+reserved}
    system = system_prompt(12,SCENARIO,1,BOARD_GUIDE)+"\n"+SWITCH_RULES+MENU_SUFFIX
    controls = {"board_all":"all_directions", "board_routes":"routes_plain"}
    save(output/"design.json",dict(select=[p.name for p in select],reserved=[p.name for p in reserved],
         method="A local square grid locates the ball, controlled defender and both projected positions "
         "after half a second at current velocities. Compare the grid against numeric coordinates and velocities "
         "with identical keys. Test all eight directions and a shortlist of original buttons, meeting the "
         "projected next touch and covering inside it. Use no fitted weights. Require the original defensive "
         "and scoring thresholds against incumbent and no more conceded or fewer scored than the prompt with "
         "the matching menu. Validate the single selected board on sixty other fixtures."))
    def compares(r,b):
        return advances(r) and r["ga"]<=b["ga"] and r["gf"]>=b["gf"]
    for stage,paths,group in (("selection",select,"train"),("reserved",reserved,"test")):
        if stage=="reserved":
            cohort(paths,group,cache,turns=True)
            fill(paths,group,cache)
        results = {}
        for style in dict.fromkeys((*controls.values(),*controls)):
            cfg = dict(style=style,system=system)
            results[style] = measure(paths,group,cfg,cache,output)
            print(stage,style,results[style],flush=True)
        save(output/(stage+".json"),results)
        good = [s for s,control in controls.items() if compares(results[s],results[control])]
        if not good:
            save(output/"decision.json",dict(stopped=stage))
            return
        best = max(good,key=lambda s:(-results[s]["ga"],results[s]["gf"],results[s]["regains_3s"]))
        controls = {best:controls[best]}
    save(output/"decision.json",dict(advance=True,config=dict(style=best,system=system)))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    if "--board" in sys.argv:
        cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
        try:
            return test_boards(cache)
        finally:
            cache.db.close()
    experiment = split()
    select = experiment["select"]
    reserved = groups()["test"]
    assert len({p.name for paths in [*experiment.values(), reserved] for p in paths}) == 220
    save(OUT/"prompt-design.json", dict(styles=PLAIN+FORECAST, system=SYSTEM, select=[p.name for p in select],
         reserved=[p.name for p in reserved], method="Compare the original number of buttons and all eight directions, "
         "each with and without 1.5-second consequences. Also compare a selective offer of the incumbent route "
         "and one challenger when predicted utility improves by 0.15 and threat rises by at most 0.025. "
         "Utility is regain minus threat minus 0.15 times advance in tens of metres minus 0.08 times gap in five metres. "
         "Each scored outcome comes from a native replay of the "
         "button Inkling selects, resuming the incumbent on every later frame. Count goals in ten seconds. "
         "Require at least eight changes, fewer goals conceded, no fewer scored and no more original-attack goals "
         "in selection and reserved fixtures. Freeze one candidate for reserved fixtures."))
    cache = DecisionCache(CACHE, "", (PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        configurations = {style:dict(style=style, system=SYSTEM) for style in PLAIN}
        if "--plain" not in sys.argv:
            calibration = json.loads((OUT/"calibration.json").read_text())
            if calibration["usable"]:
                configurations.update({style:dict(calibration["config"], style=style, system=SYSTEM) for style in FORECAST})
        results = {}
        for style, config in configurations.items():
            results[style] = measure(select, "train", config, cache)
            print(style, results[style], flush=True)
        if "--plain" in sys.argv:
            save(OUT/"plain-selection.json", results)
            return
        save(OUT/"selection.json", results)
        valid = [s for s, a in results.items() if advances(a)]
        if not valid:
            save(OUT/"decision.json", dict(stopped="selection"))
            return
        style = max(valid, key=lambda s:(-results[s]["ga"], results[s]["gf"], results[s]["regains_3s"]))
        cfg = configurations[style]
        save(OUT/"selected.json", cfg)
        cohort(reserved, "test", cache, turns=True)
        fill(reserved, "test", cache)
        result = measure(reserved, "test", cfg, cache)
        print("reserved", style, result, flush=True)
        save(OUT/"reserved.json", {style:result})
        save(OUT/"decision.json", dict(advance=advances(result), config=cfg, stage="reserved"))
    finally:
        cache.db.close()


if __name__ == "__main__":
    main()
