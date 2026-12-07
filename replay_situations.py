"""Compare frozen Inkling prompts from identical native checkpoints before conceded goals and matched escapes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import hashlib
from pathlib import Path
import subprocess
import sys

from evaluate_inkling import DecisionCache, ROOT, SCENARIO, simulator_slot
from match_store import load_match, save
from player_context import ACTIONS, EXPERIMENT_VIEW, KEY_TO_ACTION, messages_at, system_prompt
from phase_controls import keys_for, native_controls, options


def make_cases(game, lead=64, length=96):
    rows = game["decisions"]
    states = [r["state"] for r in rows] + [game["final_state"]]
    goals = [i for i in range(1, len(states)) if states[i]["score"][1] > states[i-1]["score"][1]]
    starts = [max(0, i - lead // 2) for i in goals]
    cases = {start: "originally_conceded" for start in starts}
    for start in starts:
        target = states[start]
        choices = []
        for i in range(0, len(rows) - length // 2, 4):
            s = states[i]
            if any(abs(i-j) <= length // 2 for j in cases):
                continue
            if s["mode"] != target["mode"] or s["possession"][0] != target["possession"][0]:
                continue
            if states[i+length//2]["score"][1] != s["score"][1]:
                continue
            # Match on the location of the ball and distance to the active
            # defender at entry. The outcome is used only to label the fixture.
            x, y = s["ball"][:2]
            tx, ty = target["ball"][:2]
            mx, my = s["ours"][s["active"]]
            tmx, tmy = target["ours"][target["active"]]
            delta = abs(x-tx) + 1.5*abs(y-ty) + .5*abs((mx-x)-(tmx-tx)) + abs((my-y)-(tmy-ty))
            choices.append((delta, i))
        if choices:
            cases[min(choices)[1]] = "originally_escaped"
    return cases


def simulate(trace, configs, output, perturb):
    from football_loop import football, state
    game = load_match(trace)
    cases = make_cases(game)
    if not cases:
        return
    versions = {}
    for folder in configs:
        features = json.loads((folder / "features.json").read_text())
        tactics = (folder / "tactics.txt").read_text().strip()
        versions[folder.name] = (features, system_prompt(EXPERIMENT_VIEW, SCENARIO, 2, tactics))
    if perturb:
        versions["one_changed_key"] = (game["features"], game["system_prompt"])
    seed = game["seed"]
    controls=tuple(map(any,zip(options(game["features"]),*(options(f) for f,_ in versions.values()))))
    action_set,indices,sticky=native_controls(*controls)
    key_map=keys_for(*controls)
    def snapshot(obs, view, features):
        expected=native_controls(*options(features))[2]
        if expected!=sticky:
            obs={**obs,"sticky_actions":[obs["sticky_actions"][sticky.index(a)] for a in expected]}
        return state(obs, view, features)
    env = football.create_environment(env_name=SCENARIO, representation="raw",
            other_config_options={"game_engine_random_seed": seed, "episode_number": seed % 2, "action_set":action_set,
                                  "render_resolution_x": 960, "render_resolution_y": 540})
    def advance(key):
        observations, _, done, _ = env.step(indices[key_map[key]])
        if not done:
            observations, _, done, _ = env.step(0)
        return observations[0], done
    result = []
    try:
        original = env.reset()[0]
        rows = game["decisions"]
        for i, row in enumerate(rows[:max(cases)+1]):
            if i in cases:
                assert snapshot(original, game["view"], game["features"]) == row["state"]
                checkpoint = env.get_state()
                stop = min(i+48, len(rows))
                reference = rows[stop]["state"] if stop < len(rows) else game["final_state"]
                branch = {"frame": row["frame"], "group": cases[i], "entry_score": row["state"]["score"],
                          "reference_score": reference["score"], "alternatives": {}}
                for name, (features, prompt) in versions.items():
                    env.set_state(checkpoint)
                    obs = original
                    history = []
                    if i:
                        history.append(rows[i-1])
                    experiment = dict(view=EXPERIMENT_VIEW, system_prompt=prompt, features=features, decisions=history)
                    actions = []
                    changed_at = None
                    for j in range(i, stop):
                        current = dict(state=snapshot(obs, EXPERIMENT_VIEW, features))
                        history.append(current)
                        messages = messages_at(experiment, len(history)-1)
                        print(json.dumps([messages[0]["content"], messages[-1]["content"]]), flush=True)
                        key = json.loads(sys.stdin.readline())
                        if name == "one_changed_key" and changed_at is None:
                            import re
                            options = sorted(set(re.findall(r"(?:^|[ |])([1-9a-zA-Z])=", messages[-1]["content"])) - {key})
                            if options:
                                salt = hashlib.sha256(f"{seed}/{i}".encode()).digest()
                                key = options[int.from_bytes(salt[:2], "big") % len(options)]
                                changed_at = rows[j]["frame"]
                        current.update(reply=key, action=key_map[key])
                        actions.append(key)
                        obs, done = advance(key)
                        if done:
                            break
                    end = snapshot(obs, EXPERIMENT_VIEW, features)
                    if name != "one_changed_key" and features == game["features"] and prompt == game["system_prompt"]:
                        assert actions == [r["reply"] for r in rows[i:stop]] and end == reference
                    branch["alternatives"][name] = {"keys": "".join(actions), "score": end["score"]}
                    if name == "one_changed_key":
                        branch["alternatives"][name]["changed_frame"] = changed_at
                result.append(branch)
                env.set_state(checkpoint)
            original, _ = advance(row["reply"])
    finally:
        env.close()
    save(output / f"seed-{seed}.json", result)


def run_seed(trace, configs, output, cache, perturb):
    cmd = [str(ROOT/".football/bin/python"), "-u", __file__, "--engine", "--output", str(output),
           "--source", str(trace), "--configs", *map(str, configs)]
    if perturb:
        cmd.append("--one-key-control")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            for line in child.stdout:
                prompt, situation = json.loads(line)
                key = cache.choose(situation, prompt)
                child.stdin.write(json.dumps(key) + "\n")
                child.stdin.flush()
            if child.wait():
                raise RuntimeError(f"Native replay failed for {trace}")
        finally:
            if child.poll() is None:
                child.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--engine", action="store_true")
    parser.add_argument("--one-key-control", action="store_true",
                        help="Change the first open choice once, then resume the original policy as a sensitivity control")
    opts = parser.parse_args()
    opts.output.mkdir(parents=True, exist_ok=True)
    if opts.engine:
        with simulator_slot():
            simulate(opts.source, opts.configs, opts.output, opts.one_key_control)
        return
    if not opts.cache:
        parser.error("A hosted decision cache is required.")
    cache = DecisionCache(opts.cache, "")
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = []
            for trace in sorted(opts.source.glob("match-*.json")):
                if make_cases(load_match(trace)):
                    jobs.append(pool.submit(run_seed, trace, opts.configs, opts.output, cache, opts.one_key_control))
            for job in as_completed(jobs):
                job.result()
    finally:
        cache.db.close()
    counts = defaultdict(Counter)
    for file in sorted(opts.output.glob("seed-*.json")):
        for case in json.loads(file.read_text()):
            for name, outcome in case["alternatives"].items():
                conceded = outcome["score"][1] > case["entry_score"][1]
                counts[name,case["group"]].update(["conceded" if conceded else "escaped"])
    report = [dict(policy=k[0], group=k[1], **v) for k,v in sorted(counts.items())]
    save(opts.output/"summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
