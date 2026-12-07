"""Compare switch timings that actually select a closer defender in native replays."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys

from compare_dribble_pursuit import eligible, play
from compare_hard_archives import OUT as ARCHIVE_TRIAL, SEEDS
from match_store import save
from pass_handoff import SYSTEM, briefing
from probe_pass_handoff import MODEL, OUT
from sampling_protocol import MENU_SUFFIX


def main(stage):
    data = json.loads((OUT/"native-switch.json").read_text())
    modes = [mode for mode, r in data["groups"].items()
             if r["cases"] >= 20 and r["closer"] >= 10 and r["closer"] > 2*r["farther"]]
    design = dict(seeds=SEEDS, modes=modes, model=MODEL, system=SYSTEM + MENU_SUFFIX,
                  criterion="On the 80 archived hard matches require at least 20 opportunities, ten verified switches gaining two metres, and over twice as many helpful as harmful switches. On paired full matches require the existing hard match gate and medium safeguard. Repeat on the separate confirmation seeds.")
    file = OUT/"design.json"
    if file.exists():
        assert design == json.loads(file.read_text())
    else:
        save(file,design)
    if stage=="design":
        print(modes)
        return
    if stage=="confirmation":
        selected = json.loads((OUT/"development.json").read_text())["selected"]
        if not selected:
            raise ValueError("No development candidate passed.")
        modes = [selected]
    results = {mode:{} for mode in ["usual", *modes]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(play, OUT/stage/level/m, level, m, seeds, "pass_handoff", briefing,
                            SYSTEM+MENU_SUFFIX, MODEL):(level,m)
                for level,seeds in SEEDS[stage].items() for m in modes}
        for future in as_completed(jobs):
            level,mode = jobs[future]
            r = results[mode][level] = future.result()
            print(level,mode,[r[k] for k in ("wins","clean_wins","goals_for","goals_against","choices")],flush=True)
    for level,seeds in SEEDS[stage].items():
        baseline = ARCHIVE_TRIAL/stage/level/"usual"
        if (baseline/"summary.json").exists():
            assert all((baseline/f"match-{s}.json").exists() for s in seeds)
            r=json.loads((baseline/"summary.json").read_text())
        else:
            r=play(OUT/stage/level/"usual",level,"usual",seeds,"pass_handoff",briefing,SYSTEM+MENU_SUFFIX)
        results["usual"][level] = r
    winners = [m for m in modes if eligible(results[m],results["usual"])]
    selected = max(winners,key=lambda m:(results[m]["hard"]["clean_wins"],-results[m]["hard"]["goals_against"],
                                         results[m]["hard"]["goals_for"]), default=None)
    save(OUT/(stage+".json"),dict(results=results,selected=selected))
    print("selected",selected,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
