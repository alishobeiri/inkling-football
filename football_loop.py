"""Play Google Research Football with Inkling and revise its tactics between rounds."""

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from dotenv import load_dotenv
from gfootball import env as football

from match_store import after, load_match, save, write_match
from decision_timing import changed
from shot_button import match_horizon
from phase_controls import keys_for, native_controls, options, prompt_keys
from passing_reward import passing_stats
from own_half_possessions import own_half_outcomes
from crossing_play import crossing_stats
from player_context import (
    ACTIONS, ACTION_KEYS, KEY_TO_ACTION, KEY_VIEWS, MATCH_VIEWS, MINIMAP_VIEW, PLAYER_VIEWS, REACTIVE_VIEW, TACTICAL_VIEW, MENU_VIEW, DIRECT_VIEW, POSITIONAL_VIEW, EXPERIMENT_VIEW,
    changes, match_report, messages_at, outcome, pitch_report, relative_position, system_prompt,
)


ROOT = Path(__file__).resolve().parent
TINKER = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
INKLING = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
STICKY = ACTIONS[1:9] + ["sprint", "dribble"]
MODES = ["normal", "kickoff", "goal_kick", "free_kick", "corner", "throw_in", "penalty"]
INITIAL = "Advance toward the right goal. Shoot when close and central. Chase the ball when defending."


def post(url, body, headers):
    request = Request(url, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", **headers})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"{url} returned HTTP {error.code}: "
                           f"{error.read().decode()[:500]}") from error


def sample_hosted_key(args, messages, frame=None, prompt=None):
    # The game engine and the native Tinker sampler use separate Python environments.
    from sampling_protocol import defense_sampler
    model = defense_sampler(getattr(args, "features", {}), messages[0]["content"],
                            getattr(args, "model", None) or INKLING)
    worker = getattr(args, "_hosted_worker", None)
    if worker is None or worker.poll() is not None:
        worker = subprocess.Popen([str(ROOT / ".training/bin/python"), "-u", str(ROOT / "hosted_inkling.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        args._hosted_worker = worker
    worker.stdin.write(json.dumps(dict(frame=frame, prompt=prompt, messages=messages,
                                       checkpoint=None if model == INKLING else model)) + "\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"Hosted Inkling sampler exited with status {worker.wait()}")
    result = json.loads(line)
    if (result["model"], result["frame"], result["prompt"]) != (model, frame, prompt):
        raise ValueError("Hosted sampler response does not match the request")
    return result


def choose_action(args, messages):
    key_mode = args.view in KEY_VIEWS
    if args.player == "tinker" and key_mode and ((args.model or INKLING) == INKLING or args.model.startswith("tinker://")):
        return sample_hosted_key(args, messages)["key"]
    if args.player == "local":
        server = "http://127.0.0.1:8094"
        prompt = post(server + "/apply-template", {"messages": messages,
                      "chat_template_kwargs": {"reasoning_effort": "none"}}, {})["prompt"]
        # Inkling starts a final text turn with these two native message tokens.
        choices = list(prompt_keys(messages[0]["content"])) if key_mode else ACTIONS
        grammar = "root ::= " + " | ".join(json.dumps(action) for action in choices)
        result = post(server + "/completion", {
            "prompt": prompt + "<|message_model|><|content_text|>", "grammar": grammar,
            "temperature": 0, "n_predict": 1 if key_mode else 10, "cache_prompt": True,
        }, {})
        reply = result["content"]
    else:
        # Hosted chat also generates the native message envelope around the action key.
        result = post(TINKER + "/chat/completions",
                      {"model": args.model or INKLING, "messages": messages, "temperature": 0,
                       "reasoning_effort": "none", "max_completion_tokens": 32 if key_mode else 256},
                      {"Authorization": "Bearer " + os.environ["TINKER_API_KEY"]})
        reply = result["choices"][0]["message"].get("content") or ""
    return reply if key_mode else reply.strip()


def state(obs, view=1, features=None):
    def positions(key):
        return np.asarray(obs[key]).astype(float).round(3).tolist()
    result = {"steps_left": int(obs["steps_left"]), "score": list(map(int, obs["score"])),
            "mode": MODES[int(obs["game_mode"])], "active": int(obs["active"]),
            "ball": positions("ball"), "ball_direction": positions("ball_direction"),
            "possession": [int(obs["ball_owned_team"]), int(obs["ball_owned_player"])],
            "ours": positions("left_team"), "theirs": positions("right_team"),
            "sticky": [a for a, on in zip(native_controls(*options(features))[2] if features else STICKY,
                                         obs["sticky_actions"], strict=True) if on]}
    if view in (2, MINIMAP_VIEW, *MATCH_VIEWS):
        for key, team in (("ours", "left_team"), ("theirs", "right_team")):
            result[key + "_roles"] = list(map(int, obs[team + "_roles"]))
            result[key + "_active"] = list(map(bool, obs[team + "_active"]))
    if view in (TACTICAL_VIEW, MENU_VIEW, DIRECT_VIEW, POSITIONAL_VIEW, EXPERIMENT_VIEW):
        result["theirs_direction"] = positions("right_team_direction")
    if features and any(k in features for k in ("demonstration_context","demonstration_scout","unordered_choices","football_bearings","live_field")):
        result["ours_direction"] = positions("left_team_direction")
    if features and any(k in features for k in ("pace", "sprint_guidance", "transition_defense")):
        result["active_tired"] = round(float(obs["left_team_tired_factor"][obs["active"]]),3)
    if features and "challenge_window" in features:
        result["active_booked"] = bool(obs["left_team_yellow_card"][obs["active"]])
    return result


def play(args, seed, tactics):
    controls=options(getattr(args,"features",{}) if args.view==EXPERIMENT_VIEW else {})
    if args.view==EXPERIMENT_VIEW and "reassess_duel_speed" in getattr(args,"features",{}):
        from defensive_duel_speed import runtime
        runtime(args.features["reassess_duel_speed"])
    if args.view==EXPERIMENT_VIEW and "cover_pass_behind_presser" in getattr(args,"features",{}):
        from pass_lane_defense import runtime
        runtime(args.features["cover_pass_behind_presser"])
    action_set, indices, _ = native_controls(*controls)
    key_map = keys_for(*controls)
    env = football.create_environment(env_name=args.scenario, representation="raw",
                                      other_config_options={"game_engine_random_seed": seed,
                                                            "action_set": action_set,
                                                            "episode_number": seed % 2})
    game = {"seed": seed, "view": args.view, "decisions": [],
            "system_prompt": system_prompt(args.view, args.scenario, args.interval, tactics)}
    if args.view == EXPERIMENT_VIEW:
        game["features"] = getattr(args, "features", {})
    frames = 0
    try:
        obs = env.reset()[0]
        done = False
        while not done and frames < args.max_frames:
            row = {"frame": frames, "state": state(obs, args.view, game.get("features"))}
            game["decisions"].append(row)
            index = len(game["decisions"]) - 1
            if "pass_review" in game.get("features", {}):
                if "lead_contact" in game["features"]:
                    from lead_contact_policy import decide
                elif "turnover_cover" in game["features"]:
                    from turnover_duel import decide
                elif "outlet_pass_intent" in game["features"]:
                    from outlet_pass_intent import decide
                elif "passing_target_comparison" in game["features"]:
                    from passing_target_comparison import decide
                elif "wide_first_touch" in game["features"]:
                    from wide_first_touch import decide
                elif "interrupted_pass_aim" in game["features"]:
                    from interrupted_pass_aim import decide
                elif "progressive_onside_outlet" in game["features"]:
                    from progressive_onside_outlet import decide
                elif "release_lane_safety" in game["features"]:
                    from release_lane_safety import decide
                elif "kick_release_aim" in game["features"]:
                    from kick_release_aim import decide
                else:
                    from pass_review import decide
                reply = decide(game, index, lambda observation: choose_action(args, observation))
            else:
                reply = choose_action(args, messages_at(game, index))
            if "defend_wide_delivery" in game.get("features", {}):
                from wide_delivery import reconsider
                reply = reconsider(game,index,reply,lambda observation: choose_action(args,observation))
            if "hard_game_read" in game.get("features", {}):
                from hard_demonstration_read import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "carrier_under_pressure" in game.get("features", {}):
                from carrier_under_pressure import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "first_defender_at_loss" in game.get("features", {}):
                from first_defender_at_loss import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "central_carry_cover" in game.get("features", {}):
                from central_carry_cover import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "long_carry_screen" in game.get("features", {}):
                from long_carry_screen import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "defensive_demonstration_context" in game.get("features", {}):
                from defensive_demonstration_context import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "central_runner_cross" in game.get("features", {}):
                from central_runner_cross import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "unranked_defender_options" in game.get("features", {}):
                from unranked_defender_options import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "reassess_duel_speed" in game.get("features", {}):
                from defensive_duel_speed import reconsider
                reply = reconsider(game, index, reply, lambda observation: choose_action(args, observation))
            if "cover_pass_behind_presser" in game.get("features", {}):
                from pass_lane_defense import reconsider
                reply = reconsider(game,index,reply,lambda observation: choose_action(args,observation))
            if "box_entry_read" in game.get("features", {}):
                from box_movement_policy import reconsider
                reply = reconsider(game,index,reply,lambda observation: choose_action(args,observation))
            if game.get("features", {}).get("wing_outlet"):
                from wing_outlet_context import reconsider
                reply = reconsider(game,index,reply,lambda observation: choose_action(args,observation))
            action = key_map.get(reply) if args.view in KEY_VIEWS else reply.lower()
            if action not in indices:
                raise ValueError(f"Inkling returned an invalid action at frame {frames}: {reply!r}")
            row["action"] = action
            if reply != action:
                row["reply"] = reply
            timing = game.get("features", {}).get("cadence", {})
            steps = match_horizon(game,len(game["decisions"])-1, action, args.interval, timing)
            for i in range(min(steps, args.max_frames - frames)):
                observations, _, done, _ = env.step(indices[action] if i == 0 else 0)
                obs = observations[0]
                frames += 1
                if done or changed(row["state"], obs, timing):
                    break
        game.update(score=list(map(int, obs["score"])), frames=frames, finished=bool(done),
                    final_state=state(obs, args.view, game.get("features")))
        return game
    finally:
        try:
            env.close()
        finally:
            worker = getattr(args, "_hosted_worker", None)
            if worker is not None:
                worker.stdin.close()
                try:
                    worker.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
                del args._hosted_worker


def coach_evidence(game):
    rows = game["decisions"]
    events = {"goal": [], "possession change": [], "control switch": []}
    actions_by_possession = {}
    goal_sequences = {"scored": [], "conceded": []}
    right_choices = Counter()
    for i, row in enumerate(rows):
        before, end = row["state"], after(game, i)
        team, holder = before["possession"]
        phase = {-1: "loose ball", 0: "teammate has ball", 1: "opponent has ball"}[team]
        if team == 0 and holder == before["active"]:
            phase = "controlled player has ball"
        actions_by_possession.setdefault(phase, Counter())[row["action"]] += 1
        if row["action"] == "right":
            right_choices["total"] += 1
            if "right" in before["sticky"]:
                right_choices["already_holding_right"] += 1
            if team != 0 and before["ball"][0] < before["ours"][before["active"]][0] - 0.01:
                right_choices["opponent_or_loose_ball_more_than_one_unit_behind"] += 1
        if before["score"] != end["score"]:
            events["goal"].append(i)
            side = "scored" if end["score"][0] > before["score"][0] else "conceded"
            sequences = goal_sequences[side]
            if len(sequences) < 3:
                lead_up = [
                    {"step": step["frame"], "controlled": step["state"]["active"],
                     "player_xy": step["state"]["ours"][step["state"]["active"]],
                     "ball_xyz": step["state"]["ball"], "possession": step["state"]["possession"],
                     "action": step["action"]} for step in rows[max(0, i-4):i+1]
                ]
                sequences.append({"score_after": end["score"], "lead_up": lead_up})
        if before["possession"][0] != end["possession"][0]:
            events["possession change"].append(i)
        if before["active"] != end["active"]:
            events["control switch"].append(i)
    # Include an early and a late event of each type, then fill gaps with ordinary play.
    indices = []
    for group in events.values():
        if group:
            indices.extend([group[0], group[-1]])
    indices.extend(round(j * (len(rows) - 1) / 5) for j in range(6))
    selected = sorted(list(dict.fromkeys(indices))[:6])
    samples = []
    for i in selected:
        row = rows[i]
        end = after(game, i)
        if game["view"] in (TACTICAL_VIEW, MENU_VIEW, DIRECT_VIEW, POSITIONAL_VIEW, EXPERIMENT_VIEW):
            samples.append({"pitch_before": messages_at(game, i)[-1]["content"], "action": row["action"],
                            "observed_outcome": changes(row["state"], end), "score_after": end["score"]})
        elif game["view"] in MATCH_VIEWS:
            samples.append({"pitch_before": match_report(row, rows[i-1]["state"] if i else None, game["view"]),
                            "action": row["action"], "observed_outcome": changes(row["state"], end),
                            "score_after": end["score"],
                            "ball_displacement": relative_position(end["ball"], row["state"]["ball"])})
        else:
            samples.append({"pitch_before": pitch_report(row["state"], row["frame"]),
                            "observed_outcome": outcome(row["state"], row["action"], end)})
    return {"seed": game["seed"], "score": game["score"], "frames": game["frames"],
            "open_play_passing": passing_stats(game,track_retention=True),
            "own_half_possessions": own_half_outcomes(game),
            "open_play_crossing": crossing_stats(game),
            "finished": game["finished"], "actions": dict(Counter(row["action"] for row in rows)),
            "action_choices_by_possession_at_decision": actions_by_possession,
            "right_choices": dict(right_choices),
            "goal_sequences_in_raw_pitch_coordinates": goal_sequences,
            "event_counts": {name: len(group) for name, group in events.items()}, "samples": samples}


def coach(matches, path, next_match_context=""):
    from match_analysis import goal_rates, score_totals
    evidence = [coach_evidence(game) for game in matches]
    finished = [g["score"] for g in matches if g["finished"]]
    rates = dict(matches=len(finished), **goal_rates(score_totals(finished))) if finished else {}
    task = ("Revise the player's tactics to increase goals scored per full match and decrease goals conceded "
            "per full match. Examine attack and defense separately. When a single score is needed, use "
            "goal difference: +1 per goal scored and -1 per goal conceded. The qualification target is 20 wins in 20 "
            "fresh full matches with zero goals conceded. Passing, crossing and sprinting can help "
            "create or prevent goals. Use their counts to explain match outcomes. "
            "Inspect scoring and conceding sequences, possession, "
            "and repeated ineffective choices. Action counts are buttons pressed at decision time. "
            "In goal sequences, raw pitch x runs from -1 to 1, y from -0.42 to 0.42, and possession "
            "is [team, player] with -1 loose, 0 ours, 1 theirs. The controlled player can switch. "
            "Give short, executable in-possession and defensive instructions. Keep working tactics. Scope any "
            "new advice to the situation the samples support. Return only a standalone tactics "
            "prompt of at most 150 words. The action interface stays fixed.\n"
            "Current player prompt:\n" + matches[0]["system_prompt"] +
            "\nCompleted-match goal rates:\n" + json.dumps(rates) +
            "\nObserved matches:\n" + json.dumps(evidence, separators=(",", ":")))
    if next_match_context:
        task += "\nNext match conditions:\n" + next_match_context
    draft_file = path / "astra.txt"
    if not draft_file.exists():
        result = post("https://api.openai.com/v1/chat/completions",
                      {"model": "gpt-6.2-astra", "messages": [{"role": "user", "content": task}],
                       "reasoning_effort": "low", "max_completion_tokens": 2048},
                      {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
        draft = (result["choices"][0]["message"].get("content") or "").strip()
        if not draft:
            raise ValueError("Astra returned empty tactics")
        draft_file.write_text(draft)
    result = post("https://api.anthropic.com/v1/messages",
                  {"model": "claude-fable-5-2", "max_tokens": 4096, "output_config": {"effort": "low"},
                   "messages": [{"role": "user", "content": task + "\nAstra's proposed revision: " +
                                 draft_file.read_text() + "\nCheck Astra's advice against the outcomes and action "
                                 "interface. Resolve contradictions and return the final tactics for the next match."}]},
                  {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
    final = "\n".join(block["text"] for block in result["content"] if block["type"] == "text").strip()
    if not final:
        raise ValueError("Fable returned empty tactics")
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--matches", type=int, default=2)
    p.add_argument("--scenario", help="Scenario for a new run (default: 11_vs_11_stochastic)")
    p.add_argument("--max-frames", type=int, default=3100)
    p.add_argument("--interval", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--player", choices=["local", "tinker"], default="local")
    p.add_argument("--player-view", type=int, choices=PLAYER_VIEWS,
                   help="1 legacy JSON, 2 pitch report, 3 minimap, 4 full match, 5 action keys, "
                        "6 directional player tables, 7 possession and movement cues (default), 8 compact tactical cues, 9 named tactical options, 10 direct play options, 11 interception and first-touch options, 12 configurable match context")
    p.add_argument("--model", help="Tinker model ID or sampler checkpoint")
    p.add_argument("--tactics-file", type=Path)
    p.add_argument("--context-features", type=Path, help="Frozen context settings for player view 12")
    args = p.parse_args()
    if args.model and args.player == "local":
        p.error("--model selects hosted models. The local server loads its GGUF at startup.")
    if min(args.rounds, args.matches, args.max_frames, args.interval) < 1:
        p.error("rounds, matches, max-frames and interval must be positive")
    load_dotenv(ROOT / ".env")
    args.run.mkdir(exist_ok=True, parents=True)
    tactics = args.tactics_file.read_text().strip() if args.tactics_file else INITIAL
    manifest_file = args.run / "config.json"
    archived = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    args.scenario = args.scenario or archived.get("scenario", "11_vs_11_stochastic")
    if args.scenario == "11_vs_11_hard_stochastic":
        from qualify_inkling import require_medium_first
        require_medium_first(args.scenario)
    manifest = {k: v for k, v in vars(args).items() if k not in {"run", "tactics_file", "player_view", "context_features"}}
    manifest["initial_tactics"] = tactics
    args.features = json.loads(args.context_features.read_text()) if args.context_features else archived.get("features", {})
    if args.context_features or "features" in archived:
        manifest["features"] = args.features
    args.view = args.player_view or (EXPERIMENT_VIEW if args.context_features else REACTIVE_VIEW)
    selected_view = archived.get("player_view", args.view)
    if args.context_features and selected_view != EXPERIMENT_VIEW:
        p.error("--context-features requires player view 12.")
    if archived:
        args.view = archived.pop("player_view", 1)
        if (archived != manifest or args.view not in PLAYER_VIEWS
                or args.player_view is not None and args.player_view != args.view):
            p.error("This run directory uses a different configuration. Choose another directory.")
    else:
        save(manifest_file, dict(manifest, player_view=args.view))
    for r in range(1, args.rounds + 1):
        folder = args.run / f"round-{r:02d}"
        folder.mkdir(exist_ok=True)
        games = []
        for i in range(args.matches):
            seed = args.seed + i
            output = folder / f"match-{i+1:02d}.json"
            if not output.exists():
                write_match(output, play(args, seed, tactics))
            game = load_match(output)
            print(f"Round {r} seed {seed}: {game['score']} ({game['frames']} frames, "
                  f"{'final' if game['finished'] else 'frame limit'})", flush=True)
            games.append(game)
        if r < args.rounds:
            revision = folder / "fable.txt"
            if not revision.exists():
                revision.write_text(coach(games, folder))
            tactics = revision.read_text()


if __name__ == "__main__":
    main()
