"""Compare actual hosted decisions at identical threats with measured two-button replay outcomes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_inkling import DecisionCache, SCENARIO
from match_store import save
from player_context import ACTION_KEYS, system_prompt

BASE = ROOT / "runs/tinker-imitation/action-effects"
CACHE = ROOT / "runs/reliability/v03/hosted-actions.sqlite"


def compare(rows, choices):
    # Outside-pair replies have no replayed outcome. Compare all policies on exactly the same rows.
    results = {name: dict(compared=0, outside_pair=0, local_for=0, local_against=0,
                          final_for=0, final_against=0, different_from_usual=0) for name in choices}
    for row in rows:
        keys = {name: table[row["prompt"]] if table is not None else row["usual"]
                for name, table in choices.items()}
        for name, key in keys.items():
            results[name]["outside_pair"] += key not in row["outcomes"]
        if any(key not in row["outcomes"] for key in keys.values()):
            continue
        for name, key in keys.items():
            out = row["outcomes"][key]
            record = results[name]
            record["compared"] += 1
            record["different_from_usual"] += key != row["usual"]
            for horizon, source in (("local", "near"), ("final", "final")):
                record[horizon + "_for"] += out[source][0] - row["score"][0]
                record[horizon + "_against"] += out[source][1] - row["score"][1]
    return results


def read_cases(directory, seeds):
    cases = []
    for seed in seeds:
        path = directory / f"seed-{seed}.json"
        record = json.loads(path.read_text())
        assert record["seed"] == seed
        for c in record["cases"]:
            assert set(c["outcomes"]) == set(c["pair"]) and c["usual"] in c["pair"]
            assert len(c["pair"]) == 2 and c["pair"] == sorted(c["pair"],key=ACTION_KEYS.index)
            cases.append(dict(c, seed=seed))
    return cases


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    out = BASE / "scoreboard-assessment"
    out.mkdir(exist_ok=True)
    design = {"goal_enriched": ("scoreboard-branches", list(range(7121,7181))),
              "sampled_by_clock": ("clock-sampled-branches", list(range(7201,7261)))}
    checkpoints = {"before": BASE.parent / "goal-tuned-pair-distillation/resumable/sampler-checkpoint.txt",
                   "after": BASE / "sampler-checkpoint.txt"}
    system = system_prompt(12, SCENARIO, 1, (BASE / "tactics.txt").read_text().strip())
    due = time.monotonic() + 3*3600
    save(out / "design.json", dict(splits=design, horizon_ticks=180,
        method="Both fixed-order models select their own button. Compare with the usual ranked prompt on identical snapshots. Replay differs at one tick, followed by the same frozen actor. Outcomes are summed over sampled positions and are not match results."))
    tables = {}
    try:
        for name, cp in checkpoints.items():
            while not cp.exists():
                if time.monotonic() > due:
                    raise TimeoutError(f"No sampler for {name}")
                time.sleep(3)
            tables[name] = DecisionCache(CACHE, system, cp.read_text().strip())
        for group, (dirname, seeds) in design.items():
            folder = BASE / dirname
            while not all((folder / f"seed-{s}.json").exists() for s in seeds):
                if time.monotonic() > due:
                    raise TimeoutError(f"Unfinished defensive replays in {group}")
                time.sleep(3)
            cases = read_cases(folder,seeds)
            prompts = sorted({c["prompt"] for c in cases})
            choices = {"usual": None}
            with ThreadPoolExecutor(max_workers=8) as pool:
                for name, table in tables.items():
                    choices[name] = dict(zip(prompts, pool.map(table.choose,prompts),strict=True))
            report = dict(seeds=seeds, positions=len(cases), distinct_prompts=len(prompts),
                          counts=compare(cases,choices), choices=choices)
            save(out / f"{group}.json",report)
            print(group,report["counts"],flush=True)
    finally:
        for table in tables.values():
            table.db.close()


if __name__ == "__main__":
    main()
