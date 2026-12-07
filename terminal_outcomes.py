"""Compare individual development decisions using the final score under frozen Inkling play."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import random
import re
import sqlite3

from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import INKLING, football, state
from match_store import load_match, save
from player_context import messages_at
from pressure_controls import PRESSURE_RULES, keys_for, native_controls
from sampling_protocol import policy_id

ROOT = Path(__file__).resolve().parent / "runs"
CACHE = ROOT / "reliability/v03/hosted-actions.sqlite"
OUTPUT = ROOT / "reliability/terminal-outcomes"
REFERENCE = ROOT / "reliability/pressure-controls/central-clearance"
MENU_KEY = re.compile(r"(?<!\w)([0-9a-zA-Z])=")
DEVELOPMENT = (*range(42, 70), *range(1701, 1721))


def select_positions(game):
    buckets = defaultdict(list)
    for index, row in enumerate(game["decisions"]):
        s = row["state"]
        left = s["steps_left"]
        if not 120 <= left < 900 or s["mode"] != "normal" or abs(s["score"][0] - s["score"][1]) > 1:
            continue
        menu = messages_at(game, index)[-1]["content"]
        choices = list(dict.fromkeys(MENU_KEY.findall(menu)))
        if len(choices) < 2 or row["reply"] not in choices:
            continue
        phase = s["possession"][0]
        buckets[(phase, left >= 500)].append((index, menu, choices))
    rng = random.Random(game["seed"])
    return {i:(menu, choices) for bucket in sorted(buckets)
            for i, menu, choices in [rng.choice(buckets[bucket])]}


def collect(seed):
    path = OUTPUT / f"seed-{seed}.json"
    if path.exists():
        return
    source = REFERENCE if seed < 1701 else ROOT / "tinker-football/base"
    cfg = json.loads((source / "settings.json").read_text())
    assert cfg == json.loads((REFERENCE / "settings.json").read_text())
    game = load_match(source / f"match-{seed}.json")
    features, view, system = game["features"], game["view"], game["system_prompt"]
    assert set(features) == {"phases", "late_steps_left", "pressure", "clearance"}
    assert cfg["scenario"] == SCENARIO and cfg["interval"] == 2 and game["finished"] and game["frames"] == 3001
    starts = select_positions(game)
    answers = {}
    with sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True) as db:
        for prompt in (system, system + "\n" + PRESSURE_RULES):
            answers[prompt] = {text:json.loads(r)["key"] for text, r in db.execute(
                "SELECT observation,result FROM decisions WHERE policy=?", (policy_id(INKLING, prompt),))}
    name, indices, _ = native_controls(True)
    actions = {key:indices[action] for key, action in keys_for(True).items()}
    examples = []
    incomplete = 0
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO, representation="raw", other_config_options={
            "game_engine_random_seed":seed, "episode_number":seed % 2, "action_set":name,
            "render_resolution_x":960, "render_resolution_y":540})
        try:
            def advance(key):
                obs, _, done, _ = env.step(actions[key])
                if not done:
                    obs, _, done, _ = env.step(0)
                return obs[0], done

            single = dict(view=view, features=features, system_prompt=system, decisions=[{}])
            def finish(snapshot, key):
                env.set_state(snapshot)
                while True:
                    obs, done = advance(key)
                    if done:
                        return list(map(int, obs["score"]))
                    single["decisions"][0]["state"] = state(obs, view, features)
                    instruction, request = messages_at(single, 0)
                    key = answers[instruction["content"]].get(request["content"])
                    if key is None:
                        return None

            obs = env.reset()[0]
            for i, row in enumerate(game["decisions"]):
                if i in starts:
                    s = row["state"]
                    if state(obs, view, features) != s:
                        raise ValueError(f"Source position differs at {seed}/{row['frame']}")
                    snapshot = env.get_state()
                    menu, choices = starts[i]
                    scores = {key:finish(snapshot, key) for key in choices}
                    env.set_state(snapshot)
                    if scores[row["reply"]] != game["score"]:
                        raise ValueError(f"Control branch differs from the source score at {seed}/{row['frame']}")
                    if None in scores.values():
                        incomplete += 1
                    else:
                        examples.append(dict(frame=row["frame"], possession=s["possession"][0], score=s["score"],
                                             menu=menu, base=row["reply"], final_scores=scores))
                obs, done = advance(row["reply"])
            assert done and list(obs["score"]) == game["score"]
        finally:
            env.close()
    save(path, dict(seed=seed, source_score=game["score"], selected=len(starts),
                    incomplete=incomplete, examples=examples))
    print(f"Seed {seed}: {len(examples)} fully paired positions", flush=True)


def summarize():
    # A match can yield several related decisions. Keep seed-level pairs together when comparing choices.
    groups = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(int)
    for seed in DEVELOPMENT:
        data = json.loads((OUTPUT / f"seed-{seed}.json").read_text())
        totals["seeds"] += 1
        totals["positions_selected"] += data["selected"]
        totals["incomplete_positions"] += data["incomplete"]
        for ex in data["examples"]:
            scores = ex["final_scores"]
            assert scores[ex["base"]] == data["source_score"]
            totals["paired_positions"] += 1
            totals["full_branches"] += len(scores)
            totals["score_changed"] += len(set(map(tuple, scores.values()))) > 1
            totals["win_changed"] += len({a>b for a,b in scores.values()}) > 1
            totals["clean_win_changed"] += len({a>0 and b==0 for a,b in scores.values()}) > 1
            menu = ex["menu"]
            options = list(MENU_KEY.finditer(menu))
            labels = {match[1]:menu[match.end():options[i+1].start() if i+1<len(options) else len(menu)].strip(" |")
                      for i, match in enumerate(options)}
            for first, second in combinations(sorted(scores, key=labels.get), 2):
                left, right = labels[first], labels[second]
                if left == right:
                    continue
                a, b = scores[first]
                c, d = scores[second]
                groups[(left, right)][seed].append((a-c, b-d, (a-b)-(c-d), int(a>b)-int(c>d)))
    contrasts = []
    for (first, second), matches in sorted(groups.items()):
        sides = []
        for seeds in (range(42, 70), range(1701, 1721)):
            paired = [matches[seed] for seed in seeds if seed in matches]
            if not paired:
                break
            # Each match has equal weight irrespective of how often this pair appeared.
            effects = [tuple(sum(value)/len(group) for value in zip(*group)) for group in paired]
            mean = [round(sum(column)/len(effects), 4) for column in zip(*effects)]
            sides.append(dict(seeds=len(paired), positions=sum(map(len, paired)), mean_first_minus_second=mean))
        if len(sides)==2:
            contrasts.append(dict(first=first, second=second, original=sides[0], secondary=sides[1]))
    save(OUTPUT/"summary.json", dict(totals=dict(totals), metrics=["goals scored", "goals conceded", "goal difference", "win"],
                                      comparisons=contrasts))
    return dict(totals)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(collect, DEVELOPMENT))
    print(summarize(), flush=True)
