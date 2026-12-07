"""Test only keeper instructions that held up on separate native one-on-one replays."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import sys

from compare_dribble_pursuit import eligible, play
from compare_hard_archives import OUT as ARCHIVE, SEEDS
from keeper_angle import SYSTEM, briefing
from match_store import save
from probe_keeper_angle import OUT
from sampling_protocol import MENU_SUFFIX

CONFIRM = {"hard":list(range(15525,15565)), "medium":list(range(15525,15545))}


def main(stage):
    modes = []
    for name, mode in (("", "twelve"), ("-square-pass","isolated")):
        paths = [OUT/(split+name+".json") for split in ("development","reserved")]
        if not all(p.is_file() for p in paths):
            continue
        passed = [json.loads(p.read_text())["passed"] for p in paths]
        replicated = all(p is True for p in passed) if name else all(12 in p for p in passed)
        if replicated:
            modes.append(mode)
    plan = dict(modes=modes,stages={"development":SEEDS["development"],"confirmation":CONFIRM},
                method="Preserve the incumbent's outfield menu. On unscreened arrivals offer calling the keeper out, then offer a recall after 1.2 seconds. The isolated variant also checks for an open square pass. Require the existing paired hard/medium match gate and strictly fewer hard concessions. Repeat on untouched seeds and then qualify.")
    f = OUT/"match-design.json"
    if f.exists(): assert json.loads(f.read_text())==plan
    else: save(f,plan)
    if stage=="design" or not modes:
        print("Eligible keeper variants",modes)
        return
    seeds = plan["stages"][stage]
    if stage=="confirmation":
        modes=[json.loads((OUT/"development-matches.json").read_text())["selected"]]
        assert all(modes)
    jobs_to_run = modes if stage=="development" else ["usual",*modes]
    results={m:{} for m in ["usual",*modes]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(play,OUT/"matches"/stage/level/m,level,m,fixtures,"keeper_rush",briefing,
                          SYSTEM+MENU_SUFFIX,dict(duration=12,screening_rule="one_on_one")):(level,m)
              for level,fixtures in seeds.items() for m in jobs_to_run}
        for job in as_completed(jobs):
            level,m=jobs[job]
            r=results[m][level]=job.result()
            print(level,m,[r[k] for k in ("wins","clean_wins","goals_for","goals_against","choices")],flush=True)
    if stage=="development":
        for level in seeds:
            results["usual"][level]=json.loads((ARCHIVE/stage/level/"usual/summary.json").read_text())
    passed=[m for m in modes if eligible(results[m],results["usual"]) and results[m]["hard"]["goals_against"]<results["usual"]["hard"]["goals_against"]]
    selected=max(passed,key=lambda m:(results[m]["hard"]["clean_wins"],-results[m]["hard"]["goals_against"]),default=None)
    save(OUT/(stage+"-matches.json"),dict(results=results,selected=selected))
    print("selected",selected,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
