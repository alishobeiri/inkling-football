"""Evaluate a frozen Inkling prompt on full seeded 11v11 matches, caching only identical requests."""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager, ExitStack
import fcntl
import os
import select
import time
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Lock

from match_store import digest, load_match, save, write_match
from sampling_protocol import policy_id
from phase_controls import keys_for, native_controls, options
from decision_timing import changed
from lead_management import match_horizon
from player_context import ACTIONS, KEY_TO_ACTION, EXPERIMENT_VIEW, POSITIONAL_VIEW, DIRECT_VIEW, MENU_VIEW, TACTICAL_VIEW, messages_at, system_prompt

ROOT = Path(__file__).resolve().parent
SCENARIO = "11_vs_11_stochastic"
DIFFICULTIES = {"easy":"11_vs_11_easy_stochastic", "medium":SCENARIO, "hard":"11_vs_11_hard_stochastic"}


@contextmanager
def simulator_slot(interactive=False):
    # A streamed game waits on a hosted action many times per match. Reserve
    # short execution slices so it doesn't requeue behind whole offline rollouts.
    locks = ROOT / ".deps" / "simulator-slots"
    capacity = min(8, max(1, (os.cpu_count() or 2) - 2))
    if interactive:
        locks = locks / "streaming"
        capacity = min(4, max(1, (os.cpu_count() or 2)//3))
    locks.mkdir(parents=True, exist_ok=True)
    slot = None
    # Queue launches behind a single waiter. A fast series of new matches
    # otherwise repeatedly takes slots from an older, nearly completed cohort.
    with (locks / "admission").open("a") as admission:
        fcntl.flock(admission,fcntl.LOCK_EX)
        while slot is None:
            for i in range(capacity):
                handle = (locks / str(i)).open("a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                slot = handle
                break
            if slot is None:
                time.sleep(.01)
    try:
        yield
    finally:
        slot.close()


def engine(folder, seed, interval, view, record, scenario=SCENARIO, reuse_replies=False, cpu_slots=None,
           cached_model=None, cache_db=None):
    from football_loop import football, state
    folder.mkdir(parents=True, exist_ok=True)
    tactics = (folder / "tactics.txt").read_text().strip()
    game = dict(seed=seed, view=view, decisions=[], system_prompt=system_prompt(view, scenario, interval, tactics))
    if view == EXPERIMENT_VIEW:
        game["features"] = json.loads((folder / "features.json").read_text())
    controls = options(game.get("features", {}))
    action_set, indices, _ = native_controls(*controls)
    key_map = keys_for(*controls)
    env = football.create_environment(env_name=scenario, representation="raw", render=record,
        other_config_options={"game_engine_random_seed": seed, "episode_number": seed % 2, "action_set":action_set,
                              "render_resolution_x":960, "render_resolution_y":540})
    encoder = None
    if record:
        import cv2
        partial = folder / f"match-{seed}.partial.mp4"
        encoder = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
            "-s","960x580","-r","10","-i","pipe:0","-an","-c:v","libx264","-preset","veryfast","-crf","21",
            "-pix_fmt","yuv420p","-movflags","+faststart",str(partial)], stdin=subprocess.PIPE)
        def emit(obs, text):
            image = cv2.copyMakeBorder(obs["frame"],0,40,0,0,cv2.BORDER_CONSTANT,value=(22,28,34))
            cv2.putText(image,text,(14,567),cv2.FONT_HERSHEY_SIMPLEX,.60,(240,246,238),1,cv2.LINE_AA)
            encoder.stdin.write(image.tobytes())
    try:
        obs = env.reset()[0]
        tick, done = 0, False
        slice_start = 0
        replies = {}
        loaded_systems = set()
        def sample(msg):
            nonlocal slice_start
            request = msg[-1]["content"]
            if msg[0]["content"] != game["system_prompt"]:
                request = [msg[0]["content"], request]
            identity = (msg[0]["content"], msg[-1]["content"])
            if cache_db is not None and identity[0] not in loaded_systems:
                # Import replies from this exact hosted model and system. New observations
                # still go to the parent, which samples and records the genuine reply.
                system=identity[0]
                from sampling_protocol import defense_sampler
                model = defense_sampler(game.get("features", {}), system, cached_model)
                policy=policy_id(model,system)
                rows=cache_db.execute("SELECT observation,result FROM decisions WHERE policy=?",(policy,))
                replies.update(((system,situation),json.loads(result)["key"]) for situation,result in rows)
                loaded_systems.add(system)
            if reuse_replies and identity in replies:
                key = replies[identity]
            else:
                print(json.dumps(request), flush=True)
                # A cache hit normally arrives within a few milliseconds. Let a
                # different match simulate while a new hosted decision is pending.
                if cpu_slots is not None and not select.select([sys.stdin], [], [], .01)[0]:
                    cpu_slots.close()
                    result = sys.stdin.readline()
                    if result:
                        cpu_slots.enter_context(simulator_slot(interactive=True))
                        slice_start = tick
                else:
                    result = sys.stdin.readline()
                if not result:
                    raise RuntimeError("The hosted policy connection closed")
                key = json.loads(result)
                if reuse_replies:
                    replies[identity] = key
            return key

        while not done:
            row = dict(frame=tick, state=state(obs, view, game.get("features")))
            game["decisions"].append(row)
            index = len(game["decisions"])-1
            if "pass_review" in game.get("features", {}):
                if "pending_outlet_context" in game["features"]:
                    from pending_outlet_read import decide
                elif "lead_contact" in game["features"]:
                    from lead_contact_policy import decide
                elif "turnover_cover" in game["features"]:
                    from turnover_duel import decide
                elif "outlet_pass_intent" in game["features"]:
                    from outlet_pass_intent import decide
                elif "contested_sprint" in game["features"]:
                    from sprint_contested_touch import decide
                elif "passing_target_comparison" in game["features"]:
                    from passing_target_comparison import decide
                elif "wide_first_touch" in game["features"]:
                    from wide_first_touch import decide
                elif "interrupted_pass_aim" in game["features"]:
                    from interrupted_pass_aim import decide
                elif "progressive_onside_outlet" in game["features"]:
                    from progressive_onside_outlet import decide
                elif "predicted_shot_defense" in game["features"]:
                    from predicted_shot_defense import decide
                elif "follow_named_runner" in game["features"]:
                    from follow_named_runner import decide
                elif "situational_long_review" in game["features"]:
                    from situational_long_review import decide
                elif "protected_early_pass" in game["features"]:
                    from protected_early_pass import decide
                elif "lead_long_review" in game["features"]:
                    from lead_long_review import decide
                elif "early_onside_pass" in game["features"]:
                    from early_onside_pass import decide
                elif "protect_lead_pass" in game["features"]:
                    from protect_lead_pass import decide
                elif "release_lane_safety" in game["features"]:
                    from release_lane_safety import decide
                elif "kick_release_aim" in game["features"]:
                    from kick_release_aim import decide
                else:
                    from pass_review import decide
                key = decide(game, index, sample)
            else:
                key = sample(messages_at(game, index))
            if "defend_wide_delivery" in game.get("features", {}):
                from wide_delivery import reconsider
                key = reconsider(game,index,key,sample)
            if "hard_game_read" in game.get("features", {}):
                from hard_demonstration_read import reconsider
                key = reconsider(game, index, key, sample)
            if "carrier_under_pressure" in game.get("features", {}):
                from carrier_under_pressure import reconsider
                key = reconsider(game, index, key, sample)
            if "first_defender_at_loss" in game.get("features", {}):
                from first_defender_at_loss import reconsider
                key = reconsider(game, index, key, sample)
            if "central_carry_cover" in game.get("features", {}):
                from central_carry_cover import reconsider
                key = reconsider(game, index, key, sample)
            if "long_carry_screen" in game.get("features", {}):
                from long_carry_screen import reconsider
                key = reconsider(game, index, key, sample)
            if "defensive_demonstration_context" in game.get("features", {}):
                from defensive_demonstration_context import reconsider
                key = reconsider(game, index, key, sample)
            if "central_runner_cross" in game.get("features", {}):
                from central_runner_cross import reconsider
                key = reconsider(game, index, key, sample)
            if "unranked_defender_options" in game.get("features", {}):
                if "second_read_after" in game["features"]["unranked_defender_options"]:
                    from second_defender_read import reconsider
                else:
                    from unranked_defender_options import reconsider
                key = reconsider(game, index, key, sample)
            if "goalward_kick" in game.get("features", {}):
                if game["features"]["goalward_kick"].get("goal_line_only"):
                    from goalward_trajectory import reconsider
                else:
                    from goalward_kick_policy import reconsider
                key = reconsider(game, index, key, sample)
            if "reassess_duel_speed" in game.get("features", {}):
                from defensive_duel_speed import reconsider
                key = reconsider(game, index, key, sample)
            if "cover_pass_behind_presser" in game.get("features", {}):
                from pass_lane_defense import reconsider
                key = reconsider(game,index,key,sample)
            if "box_entry_read" in game.get("features", {}):
                from box_movement_policy import reconsider
                key = reconsider(game,index,key,sample)
            if game.get("features", {}).get("wing_outlet"):
                from wing_outlet_context import reconsider
                key = reconsider(game,index,key,sample)
            action = key_map[key]
            row.update(action=action, reply=key)
            timing=game.get("features",{}).get("cadence",{})
            for j in range(match_horizon(game,len(game["decisions"])-1,action,interval,timing)):
                if record:
                    emit(obs,f"Inkling 2 Mini  |  #{int(obs['active'])}  |  {action.replace('_',' ')}")
                observations, _, done, _ = env.step(indices[action] if j == 0 else 0)
                obs = observations[0]
                tick += 1
                if done or changed(row["state"],obs,timing):
                    break
            if len(game["decisions"]) % 50 == 0 or done:
                save(folder / f"progress-{seed}.json", dict(frame=tick, score=list(map(int,obs["score"])), finished=bool(done)))
            if cpu_slots is not None and not done and tick-slice_start>=100:
                cpu_slots.close()
                cpu_slots.enter_context(simulator_slot(interactive=True))
                slice_start=tick
        game.update(frames=tick, score=list(map(int,obs["score"])), final_state=state(obs, view, game.get("features")), finished=True)
        if record:
            for _ in range(10):
                emit(obs,"Full time  |  Inkling %d - %d CPU" % tuple(game["score"]))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("The gameplay encoder failed")
            partial.replace(folder / f"match-{seed}.mp4")
        write_match(folder / f"match-{seed}.json", game)
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.stdin.close()
            encoder.wait()
        env.close()


class DecisionCache:
    def __init__(self, path, prompt, checkpoint=None):
        from hosted_inkling import MODEL
        self.prompt = prompt
        # Changing any constant part of the sampling protocol invalidates this cache.
        self.checkpoint = checkpoint
        self.model = checkpoint or MODEL
        self.policy = policy_id(self.model, prompt)
        self.path = Path(path).resolve()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.execute("CREATE TABLE IF NOT EXISTS decisions (policy TEXT, observation TEXT, result TEXT, PRIMARY KEY(policy,observation))")
        self.lock = Lock()
        self.inflight = {}
        self.client = None
        self.specialists = {}

    def register_specialists(self, features):
        from sampling_protocol import defense_sampler
        cfg = features.get("passing_target_comparison", {})
        systems = (cfg.get("hard_defense_rl_system"), cfg.get("receipt_outlet_system"),
                   features.get("lead_contact", {}).get("regain_match_read", {}).get("system"),
                   features.get("first_defender_at_loss", {}).get("system"))
        for system in dict.fromkeys(s for s in systems if s):
            checkpoint = defense_sampler(features, system, self.checkpoint)
            if checkpoint and checkpoint != self.checkpoint:
                self.specialists[system] = DecisionCache(self.path, system, checkpoint)

    def choose(self, situation, prompt=None):
        from hosted_inkling import HostedInkling
        prompt = self.prompt if prompt is None else prompt
        if prompt in self.specialists:
            return self.specialists[prompt].choose(situation, prompt)
        policy = self.policy if prompt == self.prompt else policy_id(self.model, prompt)
        identity = (policy, situation)
        with self.lock:
            saved = self.db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?", identity).fetchone()
            if saved:
                return json.loads(saved[0])["key"]
            future = self.inflight.get(identity)
            first = future is None
            if first:
                future = self.inflight[identity] = Future()
        try:
            if not first:
                return future.result()
            with self.lock:
                if self.client is None:
                    self.client = HostedInkling(self.checkpoint)
                client = self.client
            messages = [{"role":"system","content":prompt}, {"role":"user","content":situation}]
            try:
                result = client.choose(messages)
            except Exception as error:
                if "samplingclient is poisoned" not in str(error).lower():
                    raise
                # An outstanding sample can expire while the computer sleeps.
                # Reconnect to the same checkpoint and share the new client across callers.
                with self.lock:
                    if self.client is client:
                        self.client = HostedInkling(self.checkpoint)
                    client = self.client
                result = client.choose(messages)
            with self.lock:
                self.db.execute("INSERT OR IGNORE INTO decisions VALUES (?,?,?)", (*identity,json.dumps(result)))
                self.db.commit()
                stored = self.db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                                         identity).fetchone()
                key = json.loads(stored[0])["key"]
                future.set_result(key)
            return key
        except BaseException as e:
            if first:
                future.set_exception(e)
            raise
        finally:
            if first:
                with self.lock:
                    self.inflight.pop(identity, None)


def play_seed(folder, seed, interval, view, cache, record, difficulty="medium", diagnostic=False):
    path = folder / f"match-{seed}.json"
    if not path.exists():
        args = [str(ROOT/".football/bin/python"), "-u", str(Path(__file__).resolve()), str(folder), "--engine",
                "--seeds", str(seed), "--interval", str(interval), "--view", str(view), "--difficulty", difficulty]
        if diagnostic:
            args.append("--diagnostic")
        if isinstance(cache, DecisionCache):
            args.extend(["--reuse-replies","--engine-cache",str(cache.path),"--cached-model",cache.model])
        if record:
            args.append("--record")
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as worker:
            try:
                for line in worker.stdout:
                    request = json.loads(line)
                    key = cache.choose(request[1], request[0]) if isinstance(request, list) else cache.choose(request)
                    worker.stdin.write(json.dumps(key) + "\n")
                    worker.stdin.flush()
                if worker.wait():
                    raise RuntimeError(f"Football engine exited for seed {seed}")
            finally:
                if worker.poll() is None:
                    worker.terminate()
    game = load_match(path)
    assert game["finished"] and game["seed"] == seed and game["system_prompt"] == cache.prompt
    if record and not (folder / f"match-{seed}.mp4").is_file():
        raise RuntimeError("The saved match is missing its requested recording")
    return game["score"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="medium", help="Native opponent level")
    parser.add_argument("--diagnostic", action="store_true", help="Play an exploratory comparison outside the qualification ladder.")
    parser.add_argument("--interval", type=int, default=4)
    parser.add_argument("--view", type=int, choices=(TACTICAL_VIEW, MENU_VIEW, DIRECT_VIEW, POSITIONAL_VIEW, EXPERIMENT_VIEW), default=TACTICAL_VIEW)
    parser.add_argument("--cache", type=Path, help="Reuse identical rendered requests across runs")
    parser.add_argument("--checkpoint", type=Path, help="File containing the trained Tinker sampler path")
    parser.add_argument("--record", action="store_true", help="Render and record a single full game")
    parser.add_argument("--engine", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--reuse-replies", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--engine-cache",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--cached-model",help=argparse.SUPPRESS)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.diagnostic and (ROOT/"runs/staged-reliability") in (folder,*folder.parents):
        parser.error("Diagnostic matches belong outside the qualification ladder.")
    if args.difficulty == "hard" and not args.diagnostic:
        from qualify_inkling import require_medium_first
        require_medium_first(DIFFICULTIES[args.difficulty])
    if args.record and len(args.seeds) != 1:
        parser.error("Record one seed per command.")
    if args.interval < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use a positive interval and distinct seeds.")
    if args.engine:
        try:
            os.nice(9)
        except PermissionError:
            # Some local runtimes keep the process priority fixed.
            pass
        for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
            os.environ[variable]="1"
        with ExitStack() as cpu_slots:
            cpu_slots.enter_context(simulator_slot(interactive=True))
            if bool(args.engine_cache)!=bool(args.cached_model):
                parser.error("The engine cache requires its exact model identity")
            db=sqlite3.connect(args.engine_cache.resolve().as_uri()+"?mode=ro",uri=True,timeout=30) if args.engine_cache else None
            try:
                engine(folder, args.seeds[0], args.interval, args.view, args.record,
                       DIFFICULTIES[args.difficulty], args.reuse_replies, cpu_slots,args.cached_model,db)
            finally:
                if db is not None:
                    db.close()
        return
    scenario = DIFFICULTIES[args.difficulty]
    prompt = system_prompt(args.view, scenario, args.interval, (folder / "tactics.txt").read_text().strip())
    settings = dict(scenario=scenario, interval=args.interval, view=args.view, system_sha256=digest(prompt),
                    situation_code_sha256=digest((ROOT / "tactical_context.py").read_text()))
    if args.diagnostic:
        settings["evaluation_purpose"] = "diagnostic"
    if args.view in (MENU_VIEW, DIRECT_VIEW, POSITIONAL_VIEW, EXPERIMENT_VIEW):
        settings["menu_code_sha256"] = digest((ROOT / "decision_menu.py").read_text())
    if args.view == DIRECT_VIEW:
        settings["direct_code_sha256"] = digest((ROOT / "direct_play_context.py").read_text())
    if args.view == POSITIONAL_VIEW:
        settings["positional_code_sha256"] = digest((ROOT / "positional_context.py").read_text())
    if args.view == EXPERIMENT_VIEW:
        settings["report_code_sha256"] = digest((ROOT / "match_context.py").read_text())
        settings["features"] = json.loads((folder / "features.json").read_text())
        if settings["features"].get("wing_outlet"):
            from wing_outlet_context import runtime as wing_runtime
            settings["wing_outlet_sha256"] = wing_runtime()
        if "reassess_duel_speed" in settings["features"]:
            from defensive_duel_speed import runtime
            settings["reassess_duel_speed_sha256"] = runtime(settings["features"]["reassess_duel_speed"])
        if "cover_pass_behind_presser" in settings["features"]:
            from pass_lane_defense import runtime
            settings["cover_pass_behind_presser_sha256"] = runtime(settings["features"]["cover_pass_behind_presser"])
        if "box_entry_read" in settings["features"]:
            from box_entry_read import runtime
            settings["box_entry_read_sha256"] = runtime()
            if settings["features"].get("choose_box_scheme_by_cover"):
                from box_entry_scheme import runtime as scheme_runtime
                settings["box_entry_scheme_sha256"] = scheme_runtime()
            if settings["features"].get("compare_distinct_box_directions"):
                from box_movement_policy import runtime as direction_runtime
                settings["box_movement_policy_sha256"] = direction_runtime()
        if settings["features"].get("live_field"):
            settings["live_field_sha256"] = {name:digest((ROOT/(name+".py")).read_text())
                                             for name in ("live_field_context","demonstration_context")}
            if settings["features"]["live_field"]=="match":
                settings["live_field_sha256"]["match_field_context"] = digest((ROOT/"match_field_context.py").read_text())
        if settings["features"].get("keeper_distribution"):
            settings["keeper_distribution_sha256"] = digest((ROOT / "keeper_distribution.py").read_text())
        if "keeper_release" in settings["features"]:
            settings["keeper_release_sha256"] = {name:digest((ROOT/(name+".py")).read_text())
                                                 for name in ("keeper_release","keeper_distribution")}
        if "lead_management" in settings["features"]:
            settings["lead_management_sha256"] = digest((ROOT / "lead_management.py").read_text())
        if "football_bearings" in settings["features"]:
            settings["bearing_code_sha256"] = {name:digest((ROOT/(name+".py")).read_text())
                                               for name in ("bearing_context","demonstration_context")}
        if "unordered_choices" in settings["features"]:
            if "unordered_by_phase" in settings["features"]:
                import inspect
                settings["unordered_phase_sha256"] = digest(inspect.getsource(messages_at))
            settings["choice_code_sha256"] = {m:digest((ROOT/(m+".py")).read_text()) for m in
                                              ("choice_context","demonstration_context","demonstration_scout")}
        if "defensive_choice" in settings["features"]:
            settings["defensive_choice_sha256"] = {m:digest((ROOT/(m+".py")).read_text()) for m in
                                                    ("defensive_choice","match_field_context","live_field_context")}
        if "box_defense" in settings["features"]:
            settings["box_defense_sha256"] = digest((ROOT/"box_defense.py").read_text())
        if "targeted_switch" in settings["features"]:
            settings["switch_target_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                                                 for name in ("single_player_switch","midfield_screen")}
        if "switch_forecast" in settings["features"]:
            settings["switch_forecast_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                                                 for name in ("switch_forecast","forecast_switch_context","opponent_receiver")}
        if any(settings["features"].get("recovery_sequence", {}).get(k) for k in ("where","phase")):
            settings["recovery_situation_sha256"] = digest((ROOT/"recovery_danger.py").read_text())
        keeper = settings["features"].get("keeper_rush")
        if isinstance(keeper, dict) and keeper.get("screening_rule") == "one_on_one":
            settings["keeper_angle_sha256"] = {m:digest((ROOT/f"{m}.py").read_text()) for m in ("keeper_angle","keeper_support")}
        if settings["features"].get("passing_target_comparison",{}).get("show_places"):
            settings["pass_places_sha256"] = digest((ROOT/"player_pass_value.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("keeper_cover"):
            settings["keeper_cover_sha256"] = digest((ROOT/"cover_behind_keeper.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("selected_keeper"):
            settings["selected_keeper_sha256"] = digest((ROOT/"selected_keeper_cover.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("counterattack"):
            settings["counterattack_sha256"] = digest((ROOT/"counterattack_opening.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("cover_loose_ball"):
            settings["cover_loose_ball_sha256"] = digest((ROOT/"loose_ball_keeper_cover.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("hard_first_touch"):
            settings["hard_first_touch_sha256"] = digest((ROOT/"hard_first_touch.py").read_text())
        if "defend_wide_delivery" in settings["features"]:
            settings["wide_delivery_sha256"] = {n:digest((ROOT/(n+".py")).read_text()) for n in ("wide_delivery","running_ball")}
            if settings["features"]["defend_wide_delivery"].get("approach_model"):
                settings["wide_delivery_sha256"]["delivery_approach"] = digest((ROOT/"delivery_approach.py").read_text())
        if "hard_game_read" in settings["features"]:
            components = ("hard_demonstration_read", "spatial_scout", "demonstration_scout",
                          "mirrored_scout", "action_availability")
            if settings["features"]["hard_game_read"].get("own_half_pass_review"):
                components += ("hard_pass_context", "pass_recipient_forecast", "pass_delivery_value", "offside_attempt")
            if settings["features"]["hard_game_read"].get("settled_outlet_risk"):
                components += ("outlet_security",)
            settings["hard_game_read_sha256"] = {name: digest((ROOT / (name + ".py")).read_text())
                                                for name in components}
        if "pending_outlet_context" in settings["features"]:
            settings["pending_outlet_context_sha256"] = digest((ROOT/"pending_outlet_read.py").read_text())
        for name in ("carrier_under_pressure", "first_defender_at_loss", "central_carry_cover", "long_carry_screen",
                     "defensive_demonstration_context", "central_runner_cross", "unranked_defender_options"):
            if name in settings["features"]:
                settings[name + "_sha256"] = digest((ROOT / (name + ".py")).read_text())
        if "second_read_after" in settings["features"].get("unranked_defender_options", {}):
            settings["second_defender_read_sha256"] = digest((ROOT / "second_defender_read.py").read_text())
        if "goalward_kick" in settings["features"]:
            settings["goalward_kick_sha256"] = {n: digest((ROOT / (n + ".py")).read_text())
                                                for n in ("goalward_kick_context", "goalward_kick_policy")}
            if settings["features"]["goalward_kick"].get("goal_line_only"):
                settings["goalward_kick_sha256"]["goalward_trajectory"] = digest((ROOT / "goalward_trajectory.py").read_text())
        if settings["features"].get("carrier_under_pressure", {}).get("outlet_routes"):
            settings["carrying_outlet_routes_sha256"] = digest((ROOT/"carrying_outlet_routes.py").read_text())
        if "lead_contact" in settings["features"]:
            settings["lead_contact_sha256"] = {n:digest((ROOT/(n+".py")).read_text()) for n in ("lead_contact_policy","lead_reception","precontact_release")}
            if settings["features"]["lead_contact"].get("early_ground_outlet"):
                settings["early_ground_outlet_sha256"] = digest((ROOT/"early_ground_outlet.py").read_text())
            if settings["features"]["lead_contact"].get("first_ground_pass_aim"):
                settings["first_ground_pass_aim_sha256"] = digest((ROOT/"first_ground_pass_aim.py").read_text())
            if settings["features"]["lead_contact"].get("pass_delivery"):
                settings["pass_delivery_sha256"] = digest((ROOT/"pass_delivery_value.py").read_text())
                if "recipient_heads" in settings["features"]["lead_contact"]["pass_delivery"]:
                    settings["pass_recipient_sha256"] = digest((ROOT/"pass_recipient_forecast.py").read_text())
            if settings["features"]["lead_contact"].get("second_defender"):
                settings["second_defender_sha256"] = digest((ROOT/"second_defender.py").read_text())
                if settings["features"]["lead_contact"]["second_defender"].get("remember_ticks"):
                    settings["support_intent_sha256"] = digest((ROOT/"support_intent.py").read_text())
            if settings["features"]["lead_contact"].get("secure_regain_pass"):
                settings["secure_regain_pass_sha256"] = digest((ROOT/"settled_regain_outlet.py").read_text())
                settings["pass_recipient_sha256"] = digest((ROOT/"pass_recipient_forecast.py").read_text())
            if settings["features"]["lead_contact"].get("counterattack_assignment"):
                for name in ("counterattack_assignment","counterattack_exposure"):
                    settings[name+"_sha256"]=digest((ROOT/(name+".py")).read_text())
            if settings["features"]["lead_contact"].get("first_progressive_regain"):
                for name in ("first_progressive_regain","first_touch_kick","first_touch_lanes"):
                    settings[name+"_sha256"]=digest((ROOT/(name+".py")).read_text())
            if settings["features"]["lead_contact"].get("contested_touch_direction"):
                for name in ("contested_touch_direction","lead_reception"):
                    settings[name+"_sha256"]=digest((ROOT/(name+".py")).read_text())
            if settings["features"]["lead_contact"].get("first_touch_control"):
                for name in ("first_touch_control","contested_touch_direction","lead_reception"):
                    settings[name+"_sha256"]=digest((ROOT/(name+".py")).read_text())
            if settings["features"]["lead_contact"].get("first_touch_escape_lane"):
                for name in ("first_touch_escape_lane","first_touch_lanes"):
                    settings[name+"_sha256"]=digest((ROOT/(name+".py")).read_text())
            if settings["features"]["lead_contact"].get("regain_match_read"):
                for name in ("regain_match_read","regain_pass_or_carry","first_touch_lanes","first_touch_kick","forward_pass_value"):
                    settings[name+"_sha256"]=digest((ROOT/(name+".py")).read_text())
                if settings["features"]["lead_contact"]["regain_match_read"].get("delivery_counts"):
                    settings["regain_delivery_read_sha256"]=digest((ROOT/"regain_delivery_read.py").read_text())
            if settings["features"]["lead_contact"].get("recovery_example"):
                settings["recovery_example_sha256"] = digest((ROOT/"recovery_examples.py").read_text())
            if settings["features"]["lead_contact"].get("forward_pass_value"):
                settings["forward_pass_value_sha256"] = digest((ROOT/"forward_pass_value.py").read_text())
            if settings["features"]["lead_contact"].get("reception_pace"):
                settings["reception_pace_sha256"] = digest((ROOT/"reception_pace.py").read_text())
            if settings["features"]["lead_contact"].get("crowded_warning"):
                settings["crowded_warning_sha256"] = digest((ROOT/"crowded_regain.py").read_text())
        if "turnover_cover" in settings["features"]:
            settings["turnover_cover_sha256"] = digest((ROOT/"turnover_duel.py").read_text())
        if "outlet_pass_intent" in settings["features"]:
            settings["outlet_pass_intent_sha256"]={n:digest((ROOT/(n+".py")).read_text())
                for n in ("outlet_pass_intent","pass_release_routes","short_pass_projection","passing_targets")}
        if settings["features"].get("passing_target_comparison",{}).get("receipt_outlet"):
            settings["receipt_outlet_sha256"] = {name:digest((ROOT/(name+".py")).read_text())
                                                for name in ("receipt_outlet","hard_first_touch","pass_release_routes")}
            if settings["features"]["passing_target_comparison"].get("receipt_outlet_odds"):
                settings["receipt_outlet_sha256"]["odds"]=digest((ROOT/"receipt_outlet_odds.py").read_text())
            if settings["features"]["passing_target_comparison"].get("receipt_outlet_targets"):
                settings["receipt_outlet_sha256"]["targets"]=digest((ROOT/"receipt_destinations.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("first_touch_danger"):
            settings["first_touch_danger_sha256"] = digest((ROOT/"first_touch_danger.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("hard_defense_rl"):
            settings["hard_defense_rl_sha256"] = digest((ROOT/"hard_defense_rl.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("pass_outlet"):
            settings["pass_outlet_sha256"] = {n:digest((ROOT/(n+".py")).read_text())
                                              for n in ("pass_outlet_offside","native_pass_target","offside_guard")}
        if settings["features"].get("passing_target_comparison",{}).get("restart_mark"):
            settings["restart_mark_sha256"] = {n:digest((ROOT/(n+".py")).read_text())
                                              for n in ("restart_mark_runner","restart_switch_choice","restart_flight")}
        if settings["features"].get("passing_target_comparison",{}).get("restart_switch"):
            settings["restart_switch_choice_sha256"] = digest((ROOT/"restart_switch_choice.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("regain_outlet_timing"):
            settings["regain_outlet_timing_sha256"] = digest((ROOT/"first_time_regain_outlet.py").read_text())
            if settings["features"]["passing_target_comparison"].get("regain_outlet_threat"):
                settings["first_time_threat_sha256"] = digest((ROOT/"threatened_first_time_outlet.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("defender_first"):
            settings["defender_first_sha256"] = digest((ROOT/"defender_before_keeper.py").read_text())
            if settings["features"]["passing_target_comparison"].get("defender_first_lane"):
                settings["keeper_position_sha256"] = digest((ROOT/"protect_keeper_position.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("moving_receipt"):
            settings["moving_receipt_sha256"] = digest((ROOT/"receive_in_motion.py").read_text())
            if settings["features"]["passing_target_comparison"].get("moving_receipt_closing"):
                settings["closing_receiver_pressure_sha256"] = digest((ROOT/"closing_receiver_pressure.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("first_outlet"):
            settings["first_outlet_sha256"] = digest((ROOT/"first_outlet_under_pressure.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("space_before_pass"):
            settings["space_before_pass_sha256"] = digest((ROOT/"space_before_pass.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("space_before_pass_places"):
            settings["pass_receiver_place_cue_sha256"] = digest((ROOT/"pass_receiver_place_cue.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("release_direction"):
            settings["pass_direction_sha256"] = digest((ROOT/"pass_release_direction.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("release_direction") == "routes":
            settings["pass_routes_sha256"] = digest((ROOT/"pass_release_routes.py").read_text())
        if "contested_sprint" in settings["features"]:
            settings["sprint_touch_sha256"] = digest((ROOT/"sprint_contested_touch.py").read_text())
        if settings["features"].get("passing_target_comparison",{}).get("arrival_heading"):
            settings["arrival_heading_sha256"] = {name:digest((ROOT/(name+".py")).read_text())
                                                  for name in ("regain_first_heading","pass_release_routes")}
            if settings["features"]["passing_target_comparison"].get("arrival_race"):
                settings["arrival_heading_sha256"]["first_touch_race"] = digest((ROOT/"first_touch_race.py").read_text())
            if settings["features"]["passing_target_comparison"]["arrival_heading"] == "space_own_box":
                settings["arrival_heading_sha256"]["own_box_reception"] = digest((ROOT/"own_box_reception.py").read_text())
        for cue, sources in (("pass_aim_change", ("pass_aim_change","aim_specificity","pass_review","moving_offside","passing_targets","onside_passing","tactical_context","turnover_steps","sampling_protocol")),
                             ("leave_onside_runner", ("leave_onside_runner","moving_offside","onside_passing","running_ball","tactical_context","sampling_protocol")),
                             ("kick_release_aim", ("kick_release_aim","pass_review","pass_gauge","moving_offside","onside_passing","offside_attempt","passing_targets","tactical_context","sampling_protocol")),
                             ("release_lane_safety", ("release_lane_safety","kick_release_aim","pass_review","pass_gauge","moving_offside","onside_passing","offside_attempt","passing_targets","tactical_context","sampling_protocol")),
                             ("goal_line_clearance", ("goal_line_clearance","goalbound_reception","tactical_context","sampling_protocol")),
                             ("passing_target_comparison", ("passing_target_comparison","short_pass_projection","shot_preparation","protect_lead_pass","pass_review","offside_attempt","onside_passing","moving_offside","outlet_windup","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("wide_first_touch", ("wide_first_touch","short_pass_projection","shot_preparation","protect_lead_pass","pass_review","phase_controls","tactical_context","sampling_protocol")),
                             ("interrupted_pass_aim", ("interrupted_pass_aim","shot_preparation","protect_lead_pass","pass_review","phase_controls","tactical_context","sampling_protocol")),
                             ("progressive_onside_outlet", ("progressive_onside_outlet","protect_lead_pass","pass_review","offside_attempt","moving_offside","onside_passing","passing_targets","tactical_context","sampling_protocol")),
                             ("predicted_shot_defense", ("predicted_shot_defense","shot_preparation","protect_lead_pass","pass_review","phase_controls","tactical_context","sampling_protocol")),
                             ("follow_named_runner", ("follow_named_runner","protect_lead_pass","pass_review","moving_offside","onside_passing","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("situational_long_review", ("situational_long_review","lead_long_review","protect_lead_pass","pass_review","offside_guard","reviewed_delivery","moving_offside","passing_targets","tactical_context")),
                             ("protected_early_pass", ("protected_early_pass","early_onside_pass","protect_lead_pass")),
                             ("lead_long_review", ("lead_long_review","protect_lead_pass","pass_review","offside_attempt","reviewed_delivery","onside_passing","moving_offside","passing_targets","tactical_context","sampling_protocol")),
                             ("early_onside_pass", ("early_onside_pass","protect_lead_pass","offside_attempt","onside_passing","moving_offside","passing_targets","tactical_context","sampling_protocol")),
                             ("protect_lead_pass", ("protect_lead_pass","pass_review","offside_guard","reviewed_delivery","moving_offside","passing_targets","tactical_context")),
                             ("handoff_press_read", ("handoff_press_read","tactical_context","phase_controls","pressure_controls","sampling_protocol")),
                             ("delayed_pass_switch", ("delayed_pass_switch","pass_defender_assignment","defensive_switch","running_ball","opponent_receiver","tactical_context","sampling_protocol")),
                             ("selective_pass_switch", ("selective_pass_switch","loose_ball_switch","pass_defender_assignment","defensive_switch","running_ball","opponent_receiver","tactical_context","sampling_protocol")),
                             ("pass_defender_assignment", ("pass_defender_assignment","second_runner_cover","defensive_switch","running_ball","opponent_receiver","tactical_context","sampling_protocol")),
                             ("contact_speed", ("contact_speed","contested_outlet","protected_pass","passing_targets","tactical_context","sampling_protocol")),
                             ("contested_outlet", ("contested_outlet","contact_risk","protected_pass","passing_targets","onside_passing","tactical_context","sampling_protocol")),
                             ("pass_review", ("pass_review","reviewed_delivery","offside_attempt","offside_guard","moving_offside","onside_passing","passing_targets","decision_menu","turnover_steps","phase_controls","tactical_context","sampling_protocol")),
                             ("offside_attempt", ("offside_attempt","offside_guard","moving_offside","onside_passing","passing_targets","decision_menu","turnover_steps","phase_controls","tactical_context","sampling_protocol")),
                             ("offside_guard", ("offside_guard","moving_offside","onside_passing","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("restart_receiver_risk", ("restart_receiver_risk","restart_reception","restart_flight","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("restart_reception", ("restart_reception","restart_flight","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("support_followthrough", ("support_followthrough","onside_support","onside_passing","moving_offside","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("onside_support", ("onside_support","onside_passing","moving_offside","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("contested_clearance", ("contested_clearance","phase_controls","tactical_context","sampling_protocol")),
                             ("onside_windup", ("onside_windup","offside_guard","moving_offside","onside_passing","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("backward_loft", ("backward_loft","outlet_windup","onside_passing","passing_targets","possession_routes","phase_controls","tactical_context","sampling_protocol")),
                             ("return_first_touch", ("return_first_touch","possession_routes","phase_controls","tactical_context","turnover_steps","sampling_protocol")),
                             ("pass_handoff", ("pass_handoff","running_ball","opponent_receiver","phase_controls","tactical_context","sampling_protocol")),
                             ("escape_touch", ("escape_touch","possession_routes","crossing_play","onside_passing","turnover_steps","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("delivery_aim", ("delivery_aim","possession_routes","crossing_play","onside_passing","outlet_windup","turnover_steps","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("wing_service", ("wing_service","possession_routes","crossing_play","onside_passing","turnover_steps","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("possession_routes", ("possession_routes","crossing_play","onside_passing","turnover_steps","passing_targets","phase_controls","tactical_context","sampling_protocol")),
                             ("pursuit_cover", ("pursuit_cover","dribble_pursuit","tactical_context","passing_targets","phase_controls","sampling_protocol")),
                             ("dribble_pursuit", ("dribble_pursuit","tactical_context","passing_targets","phase_controls","sampling_protocol")),
                             ("box_edge_choice", ("box_edge_choice","tactical_context","passing_targets","onside_passing","sampling_protocol")),
                             ("turnover_heading", ("turnover_heading","tactical_context","phase_controls","sampling_protocol")),
                             ("field_value_defense", ("field_value_defense","tactical_context","passing_targets","sampling_protocol")),
                             ("moving_offside", ("moving_offside","onside_passing","concession_risk","passing_targets","decision_menu","sampling_protocol")),
                             ("regain_control", ("regain_control","exposed_recovery","protected_pass","passing_targets","tactical_context","phase_controls","sampling_protocol")),
                             ("wing_cutback", ("wing_cutback","onside_passing","passing_targets","tactical_context","phase_controls","sampling_protocol")),
                             ("exposed_recovery", ("exposed_recovery","passing_targets","protected_pass","tactical_context","phase_controls","sampling_protocol")),
                             ("recovery_read", ("recovery_read","recovery_sequence","central_regain","action_availability","demonstration_scout","tactical_context","sampling_protocol")),
                             ("recovery_sequence", ("recovery_sequence","central_regain","protected_pass","action_availability","demonstration_context","demonstration_scout","tactical_context","sampling_protocol")),
                             ("regain_loft", ("regain_loft","central_regain","protected_pass","demonstration_context","demonstration_scout","passing_targets","tactical_context","sampling_protocol")),
                             ("pass_reception_race", ("pass_reception_race","running_ball","tactical_context","passing_targets","phase_controls","sampling_protocol")),
                             ("central_regain", ("central_regain","protected_pass","passing_targets","tactical_context","onside_passing","phase_controls","sampling_protocol")),
                             ("possession_followup", ("possession_pass","circulation","passing_targets","onside_passing","phase_controls","sampling_protocol")),
                             ("regain_distribution", ("regain_distribution","protected_pass","passing_targets","onside_passing","phase_controls","sampling_protocol")),
                             ("assigned_duel", ("assigned_duel","mark_or_press","phase_controls","tactical_context","sampling_protocol")),
                             ("outlet_clock", ("outlet_clock","circulation","passing_targets","tactical_context","sampling_protocol")),
                             ("circulation_timing", ("circulation_timing","circulation","passing_targets","tactical_context","sampling_protocol")),
                             ("circulation", ("circulation","passing_targets","tactical_context","sampling_protocol")),
                             ("mark_or_press", ("mark_or_press","phase_controls","tactical_context","sampling_protocol")),
                             ("press_continuation", ("press_continuation","defensive_intent")),
                             ("defensive_intent", ("defensive_intent","guard_receiver","first_touch_duel","phase_controls","tactical_context","sampling_protocol")),
                             ("marking_menu", ("guard_receiver","tactical_context","sampling_protocol")),
                             ("opponent_scout", ("opponent_scout","tactical_context","sampling_protocol")),
                             ("pass_destination", ("pass_destination","short_pass_receiver","pass_counter_risk","onside_passing","passing_targets","opponent_receiver","tactical_context","turnover_steps")),
                             ("receiver_pressure", ("receiver_pressure","pass_counter_risk","onside_passing","passing_targets","opponent_receiver","tactical_context","turnover_steps")),
                             ("pass_comparison", ("pass_comparison","pass_counter_risk","onside_passing","passing_targets","opponent_receiver","tactical_context","turnover_steps")),
                             ("pass_counter_risk", ("pass_counter_risk","onside_passing","passing_targets","opponent_receiver","tactical_context","turnover_steps")),
                             ("keeper_closing_time", ("keeper_closing_time","tactical_context","passing_targets")),
                             ("receive_outlet", ("receive_outlet","tactical_context","passing_targets","onside_passing","turnover_steps")),
                             ("shooting_lane", ("shooting_lane","tactical_context","passing_targets","phase_controls","opponent_receiver")),
                             ("goal_kick_landing", ("goal_kick_landing","tactical_context","passing_targets")),
                             ("duel_forecast", ("duel_forecast","carrier_turn","box_approach","tactical_context","turnover_steps","passing_targets","opponent_receiver","phase_controls")),
                             ("shoulder_challenge", ("shoulder_challenge","phase_controls","tactical_context")),
                             ("clearance_release", ("clearance_release","passing_targets","tactical_context")),
                             ("return_combination", ("return_combination","return_run","onside_passing","passing_targets","tactical_context")),
                             ("carrier_turn", ("carrier_turn","box_approach","opponent_receiver","passing_targets","tactical_context","turnover_steps")),
                             ("return_run", ("return_run","short_pass_receiver","opponent_receiver","passing_targets","onside_passing","tactical_context")),
                             ("anticipate_loss", ("anticipate_loss","turnover_steps","passing_targets","concession_risk","tactical_context")),
                             ("race_decision", ("race_decision","running_ball","concession_risk","opponent_receiver","tactical_context")),
                             ("centre_restart", ("centre_restart","passing_targets","concession_risk","tactical_context")),
                             ("running_ball", ("running_ball","opponent_receiver","concession_risk","tactical_context")),
                             ("threatened_carry", ("threatened_carry","turnover_steps","passing_targets","tactical_context")),
                             ("reachable_handoff", ("reachable_handoff","transition_handoff","turnover_steps","passing_targets","tactical_context","opponent_receiver","switch_forecast","midfield_screen")),
                             ("transition_handoff", ("transition_handoff","turnover_steps","passing_targets","tactical_context")),
                             ("switch_play", ("switch_play","onside_passing","passing_targets","tactical_context")),
                             ("defensive_offside_line", ("defensive_offside_line","passing_targets","tactical_context")),
                             ("marking_board", ("marking_board","marking_assignments","passing_targets","tactical_context")),
                             ("regain_touch", ("regain_touch","turnover_steps","passing_targets")),
                             ("marking_assignments", ("marking_assignments","tactical_context","passing_targets")),
                             ("carry_pressure", ("carry_pressure","onside_passing","passing_targets")),
                             ("recovery_momentum", ("recovery_momentum","turnover_steps","passing_targets"))):
            if cue in settings["features"]:
                settings[cue+"_sha256"] = {m: digest((ROOT/f"{m}.py").read_text()) for m in sources}
        if "onside_passing" in settings["features"]:
            settings["onside_passing_sha256"] = {m:digest((ROOT/f"{m}.py").read_text())
                                                 for m in ("onside_passing","passing_targets","decision_menu")}
        if "restart_flight" in settings["features"]:
            settings["restart_flight_sha256"] = digest((ROOT/"restart_flight.py").read_text())
        if "turnover_steps" in settings["features"]:
            settings["turnover_steps_sha256"] = digest((ROOT/"turnover_steps.py").read_text())
        if "central_break" in settings["features"]:
            settings["central_break_sha256"] = digest((ROOT/"central_break.py").read_text())
        if "keeper_backpass" in settings["features"]:
            settings["keeper_backpass_sha256"] = {name: digest((ROOT / f"{name}.py").read_text())
                for name in ("keeper_backpass", "passing_targets", "tactical_context")}
        if "pass_length" in settings["features"]:
            settings["pass_length_sha256"]={n:digest((ROOT/(n+".py")).read_text())
                for n in ("pass_length","passing_targets","tactical_context")}
            if "pending_contact_system" in settings["features"]["pass_length"]:
                settings["pending_pass_description_sha256"]={n:digest((ROOT/(n+".py")).read_text())
                    for n in ("pending_pass_description","offside_attempt","outlet_windup","shot_preparation","sampling_protocol")}
        if "effective_play" in settings["features"]:
            settings["effective_play_sha256"]={n:digest((ROOT/(n+".py")).read_text())
                for n in ("effective_play","recent_play","action_availability")}
        if "action_availability" in settings["features"]:
            settings["action_availability_sha256"]=digest((ROOT/"action_availability.py").read_text())
        if "recent_play" in settings["features"]:
            settings["recent_play_sha256"]=digest((ROOT/"recent_play.py").read_text())
        if "wing_marking" in settings["features"]:
            settings["wing_marking_sha256"]={m:digest((ROOT/(m+".py")).read_text())
                                             for m in ("wing_marking","inside_runner","inward_pass_forecast","opponent_receiver")}
        if "winger_cover" in settings["features"]:
            settings["winger_cover_sha256"] = {m:digest((ROOT/(m+".py")).read_text())
                                               for m in ("winger_cover","inside_runner","inward_pass_forecast","opponent_receiver")}
        if "inside_runner" in settings["features"]:
            settings["inside_runner_sha256"] = {m:digest((ROOT/(m+".py")).read_text())
                                                for m in ("inside_runner","opponent_receiver")}
        if "lead_outlet" in settings["features"]:
            settings["lead_outlet_sha256"]={m:digest((ROOT/(m+".py")).read_text()) for m in ("lead_outlet","passing_lanes")}
        if "rebound_touch" in settings["features"]:
            settings["rebound_touch_sha256"]={m:digest((ROOT/(m+".py")).read_text()) for m in ("rebound_touch","goalbound_reception")}
        if "goalbound_reception" in settings["features"]:
            settings["goalbound_reception_sha256"]=digest((ROOT/"goalbound_reception.py").read_text())
        if "danger_outcomes" in settings["features"]:
            settings["danger_outcomes_sha256"]={m:digest((ROOT/(m+".py")).read_text())
                                                for m in ("danger_intervention","danger_outcome_context")}
        if "clearance_heading" in settings["features"]:
            settings["clearance_heading_sha256"] = digest((ROOT/"clearance_heading.py").read_text())
        if "danger_press" in settings["features"]:
            settings["danger_press_sha256"] = {m:digest((ROOT/(m+".py")).read_text()) for m in ("danger_press","closest_presser")}
            if settings["features"]["danger_press"].get("contain"):
                settings["contain_carrier_sha256"] = digest((ROOT/"contain_carrier.py").read_text())
            if settings["features"]["danger_press"].get("band"):
                settings["cover_band_sha256"] = {m:digest((ROOT/(m+".py")).read_text()) for m in ("cover_band","contain_carrier")}
            if "receiver" in settings["features"]["danger_press"]:
                settings["screen_entry_sha256"] = {m:digest((ROOT/(m+".py")).read_text()) for m in ("screen_entry","opponent_receiver")}
        if "closest_presser" in settings["features"]:
            settings["closest_presser_sha256"] = digest((ROOT/"closest_presser.py").read_text())
        if "handoff_window" in settings["features"]:
            settings["handoff_window_sha256"] = {m: digest((ROOT/(m+".py")).read_text())
                                                 for m in ("handoff_window","switch_forecast","opponent_receiver")}
        if "handoff_first_touch" in settings["features"]:
            settings["handoff_first_touch_sha256"] = digest((ROOT/"handoff_first_touch.py").read_text())
        if "switch_motion_read" in settings["features"]:
            settings["switch_motion_sha256"] = digest((ROOT/"switch_motion_context.py").read_text())
        if "midfield_screen" in settings["features"]:
            settings["midfield_screen_sha256"] = digest((ROOT/"midfield_screen.py").read_text())
        if "match_shape" in settings["features"]:
            settings["match_shape_sha256"] = digest((ROOT/"match_shape_context.py").read_text())
        if "action_effects" in settings["features"]:
            settings["action_effect_sha256"] = digest((ROOT/"action_effect_context.py").read_text())
        if "pass_outcomes" in settings["features"]:
            settings["pass_outcomes_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                for name in ("passing_lanes","pass_outcome_context","passing_targets")}
        if "concession_risk" in settings["features"]:
            settings["concession_risk_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                for name in ("concession_risk","spatial_scout","mirrored_scout","choice_context")}
        if "spatial_scout" in settings["features"]:
            settings["spatial_scout_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                                                for name in ("spatial_scout","mirrored_scout")}
        if "turnover_press" in settings["features"]:
            settings["turnover_press_sha256"] = digest((ROOT / "turnover_press_context.py").read_text())
        if "kick_memory" in settings["features"]:
            settings["kick_memory_sha256"] = digest((ROOT / "kick_memory.py").read_text())
        if "ground_reception" in settings["features"]:
            settings["ground_reception_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                                                   for name in ("ground_reception","reception_context")}
        if "mirrored_scout" in settings["features"]:
            settings["mirrored_scout_sha256"] = digest((ROOT / "mirrored_scout.py").read_text())
        if "receiver_defense" in settings["features"]:
            settings["receiver_defense_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                                                   for name in ("receiver_defense_context","opponent_receiver")}
        if "forecast_defense" in settings["features"]:
            settings["forecast_defense_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                                                   for name in ("forecast_defense_context","opponent_forecast")}
        if "field_context_phases" in settings["features"]:
            settings["field_context_phases_sha256"] = digest((ROOT / "field_context_phases.py").read_text())
        if "kick_direction" in settings["features"]:
            settings["kick_direction_sha256"] = digest((ROOT / "kick_direction_context.py").read_text())
        if "clearance_followthrough" in settings["features"]:
            settings["clearance_followthrough_sha256"] = digest((ROOT / "clearance_followthrough.py").read_text())
        if "soft_defender" in settings["features"]:
            settings["soft_defender_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                                                 for name in ("soft_defender","team_motion")}
        if "incoming_cross" in settings["features"]:
            settings["incoming_cross_sha256"] = {name:digest((ROOT/f"{name}.py").read_text())
                                                  for name in ("aerial_context","aerial_defense")}
        if "possession_outlet" in settings["features"]:
            settings["possession_outlet_sha256"] = digest((ROOT / "possession_outlet.py").read_text())
        if "wide_clearance" in settings["features"]:
            settings["clearance_context_sha256"] = digest((ROOT / "clearance_context.py").read_text())
        if "timed_press_release" in settings["features"]:
            settings["timed_press_release_sha256"] = digest((ROOT/"press_release_context.py").read_text())
        if "defensive_preferences" in settings["features"]:
            settings["defensive_preferences_sha256"] = digest((ROOT/"defensive_preferences.py").read_text())
        if "demonstration_scout" in settings["features"]:
            settings["demonstration_scout_sha256"] = digest((ROOT / "demonstration_scout.py").read_text())
            settings["demonstration_timing_sha256"] = digest((ROOT / "shot_button.py").read_text())
            if settings["features"]["demonstration_scout"].get("geometry")=="team_motion":
                settings["team_motion_sha256"] = digest((ROOT / "team_motion.py").read_text())
        if "demonstration_context" in settings["features"] or "demonstration_scout" in settings["features"]:
            settings["demonstration_context_sha256"] = digest((ROOT / "demonstration_context.py").read_text())
        if "forward_pass_review" in settings["features"]:
            settings["pass_review_sha256"] = digest((ROOT / "player_context.py").read_text())
        if "finishing_forecast" in settings["features"]:
            settings["finishing_forecast_sha256"] = digest((ROOT / "finishing_forecast.py").read_text())
            settings["shot_geometry_sha256"] = digest((ROOT / "shooting_window.py").read_text())
        if "shot_button" in settings["features"]:
            settings["shot_button_sha256"] = digest((ROOT / "shot_button.py").read_text())
            settings["shot_geometry_sha256"] = digest((ROOT / "shooting_window.py").read_text())
        if "shooting_window" in settings["features"]:
            settings["shooting_window_sha256"] = digest((ROOT / "shooting_window.py").read_text())
        if "press_read" in settings["features"]:
            settings["press_read_sha256"] = digest((ROOT / "press_read.py").read_text())
        if "keeper_timing" in settings["features"]:
            settings["keeper_timing_sha256"] = digest((ROOT / "keeper_timing.py").read_text())
        if "outlet_coaching" in settings["features"]:
            settings["outlet_context_sha256"] = digest((ROOT / "outlet_context.py").read_text())
        if "phase_uses" in settings["features"]:
            settings["phase_routing_sha256"] = digest((ROOT / "player_context.py").read_text())
        if "finish_angle" in settings["features"]:
            settings["finish_angle_sha256"]=digest((ROOT / "finishing_angle.py").read_text())
        if settings["features"].get("crossing"):
            settings["crossing_code_sha256"] = digest((ROOT/"crossing_play.py").read_text())
        if "sprint_guidance" in settings["features"]:
            settings["sprint_code_sha256"] = digest((ROOT / "sprint_context.py").read_text())
        if settings["features"].get("passing_incentive"):
            components = ("passing_incentive","passing_reward","passing_targets")
            settings["passing_code_sha256"] = {m:digest((ROOT/(m+".py")).read_text()) for m in components}
        if "box_approach" in settings["features"]:
            settings["action_set"] = "original 19 plus pressure and keeper controls with releases"
            settings["box_approach_sha256"] = {m:digest((ROOT/f"{m}.py").read_text()) for m in
                                               ("box_approach","tactical_context","pressure_controls","phase_controls")}
        if "switch_followup" in settings["features"]:
            settings["action_set"] = "original 19 plus pressure and team pressure with releases"
            settings["switch_followup_sha256"] = {m:digest((ROOT/f"{m}.py").read_text()) for m in
                                                  ("switch_followup","pressure_controls","phase_controls")}
        if settings["features"].get("passing_target_comparison",{}).get("box_handoff"):
            settings["action_set"] = "original 19 plus pressure and team pressure with releases"
            settings["box_handoff_sha256"] = {m:digest((ROOT/f"{m}.py").read_text()) for m in
                                              ("box_receiver_handoff","pressure_controls","phase_controls","switch_followup")}
        if any(name in settings["features"] for name in ("shoulder_challenge","shooting_lane","defensive_intent","mark_or_press","assigned_duel")):
            settings["action_set"] = "original 19 plus pressure and team pressure with releases"
        if "pressure" in settings["features"]:
            if "challenge_window" in settings["features"]:
                settings["challenge_window_sha256"] = digest((ROOT / "challenge_window.py").read_text())
            if "transition_defense" in settings["features"]:
                settings["transition_defense_sha256"] = digest((ROOT / "transition_defense.py").read_text())
            settings["action_set"] = "original 19 plus pressure and team pressure with releases"
            settings["pressure_controls_sha256"] = digest((ROOT / "pressure_controls.py").read_text())
            settings["pressure_context_sha256"] = digest((ROOT / "pressure_context.py").read_text())
            if "shape" in settings["features"]["pressure"]:
                settings["coordinated_press_sha256"] = digest((ROOT / "coordinated_press.py").read_text())
        if "retention" in settings["features"]:
            settings["retention_code_sha256"] = digest((ROOT / "retention_context.py").read_text())
            settings["target_code_sha256"] = digest((ROOT / "passing_targets.py").read_text())
        if "defensive_switch" in settings["features"] or "attacking_run" in settings["features"]:
            settings["action_set"] = settings.get("action_set","original 19")+" plus native switch"
            settings["switch_sha256"] = digest((ROOT / "defensive_switch.py").read_text())
        if "keeper_rush" in settings["features"]:
            settings["action_set"] = settings.get("action_set","original 19")+" plus keeper rush and release"
        if "keeper_rush" in settings["features"] or "attacking_run" in settings["features"]:
            settings["phase_controls_sha256"] = digest((ROOT / "phase_controls.py").read_text())
        if "clearance" in settings["features"]:
            settings["clearance_code_sha256"] = digest((ROOT / "clearance_context.py").read_text())
        if "score_plans" in settings["features"]:
            components = ("player_context", "game_management", "possession_context", "possession_shape",
                          "set_piece_context", "defensive_context", "duel_context")
            settings["plan_code_sha256"] = {module: digest((ROOT / (module + ".py")).read_text())
                                             for module in components}
        if "duel" in settings["features"]:
            settings["duel_code_sha256"] = digest((ROOT / "duel_context.py").read_text())
        if "deliberation" in settings["features"]:
            settings["decision_code_sha256"] = digest((ROOT / "critical_context.py").read_text())
            settings["sampler_code_sha256"] = digest((ROOT / "hosted_inkling.py").read_text())
            settings["sampling_protocol_sha256"] = digest((ROOT / "sampling_protocol.py").read_text())
        if "cadence" in settings["features"]:
            settings["cadence_code_sha256"] = digest((ROOT / "decision_timing.py").read_text())
        if "marking" in settings["features"]:
            settings["marking_code_sha256"] = digest((ROOT / "marking_context.py").read_text())
        if "recovery" in settings["features"]:
            settings["recovery_code_sha256"] = digest((ROOT / "recovery_context.py").read_text())
        if "interception_forecast" in settings["features"]:
            settings["forecast_code_sha256"] = digest((ROOT / "predicted_intercept.py").read_text())
            settings["forecast_features_sha256"] = digest((ROOT / "pitch_prediction.py").read_text())
        if "goal_cover" in settings["features"]:
            settings["goal_cover_code_sha256"] = digest((ROOT / "goal_cover.py").read_text())
        if "pace" in settings["features"]:
            settings["pace_code_sha256"] = digest((ROOT / "pace_context.py").read_text())
        if "possession_shape" in settings["features"]:
            settings["shape_code_sha256"] = digest((ROOT / "possession_shape.py").read_text())
        if "scout" in settings["features"]:
            settings["scouting_code_sha256"] = digest((ROOT / "scouting_report.py").read_text())
            settings["scout_features_sha256"] = digest((ROOT / "scout_context.py").read_text())
        if "specialist" in settings["features"]:
            settings["phase_code_sha256"] = digest((ROOT / "phase_policy.py").read_text())
            settings["direct_phase_code_sha256"] = digest((ROOT / "positional_context.py").read_text())
        if "defending" in settings["features"]:
            settings["defensive_code_sha256"] = digest((ROOT / "defensive_context.py").read_text())
        if "situations" in settings["features"]:
            settings["set_piece_code_sha256"] = digest((ROOT / "set_piece_context.py").read_text())
        if "phases" in settings["features"]:
            settings["manager_code_sha256"] = digest((ROOT / "game_management.py").read_text())
        if "attack" in settings["features"] or "phases" in settings["features"]:
            settings["attack_code_sha256"] = digest((ROOT / "possession_context.py").read_text())
    manifest = folder / "settings.json"
    checkpoint = args.checkpoint.read_text().strip() if args.checkpoint else None
    if args.checkpoint:
        if not checkpoint.startswith("tinker://"):
            parser.error("Expected a Tinker sampler checkpoint path.")
        settings["sampler_checkpoint"] = checkpoint
    if args.record:
        settings["render"] = True
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Use a new folder for changed evaluation settings.")
    save(manifest, settings)
    cache = DecisionCache(args.cache or folder / "hosted-actions.sqlite", prompt, checkpoint)
    cache.register_specialists(settings.get("features", {}))
    try:
        scores = []
        with ThreadPoolExecutor(max_workers=min(6,len(args.seeds))) as pool:
            futures = {pool.submit(play_seed, folder, seed, args.interval, args.view, cache, args.record,args.difficulty,args.diagnostic):seed for seed in args.seeds}
            for f in as_completed(futures):
                score = f.result()
                scores.append(score)
                print(f"Full time seed {futures[f]}: {score}", flush=True)
        from match_analysis import goal_rates, score_totals
        totals = score_totals(scores)
        print(json.dumps(dict(difficulty=args.difficulty,matches=len(scores),**totals,**goal_rates(totals))),flush=True)
    finally:
        for specialist in cache.specialists.values():
            specialist.db.close()
        cache.db.close()


if __name__ == "__main__":
    main()
