"""Export a verified replay of saved match actions."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from gfootball import env as football

from football_loop import state
from match_store import load_match
from phase_controls import keys_for, native_controls, options


def video_frame(obs, label, action, final, pipe, normal_speed=False):
    image = cv2.cvtColor(obs["frame"], cv2.COLOR_RGB2BGR)
    image = cv2.copyMakeBorder(image, 0, 72, 0, 0, cv2.BORDER_CONSTANT, value=(34, 28, 22))
    cv2.putText(image, label, (20, 570), cv2.FONT_HERSHEY_SIMPLEX, .73,
                (249, 249, 249), 1, cv2.LINE_AA)
    prefix = "Normal speed" if normal_speed else "Half speed"
    cv2.putText(image, f"{prefix}    |    Active #{int(obs['active'])}    |    Last decision: {action}", (21, 598),
                cv2.FONT_HERSHEY_SIMPLEX, .54, (218, 212, 202), 1, cv2.LINE_AA)
    if final or normal_speed:
        us, them = obs["score"]
        cv2.putText(image, f"{final or 'Score'}   {us} - {them}", (750, 583),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (163, 232, 188), 2, cv2.LINE_AA)
    buf = image.tobytes()
    for _ in range((10 if final else 1) if normal_speed else (25 if final else 5)):
        pipe.write(buf)


def replay(path, scenario, pipe, normal_speed=False, overhead=False, until_frame=None):
    game = load_match(path)
    seed = game["seed"]
    features = game.get("features", {})
    action_set, indices, _ = native_controls(*options(features))
    env_options = {"env_name": scenario, "representation": "raw", "other_config_options": {
        "game_engine_random_seed": seed, "action_set": action_set, "episode_number": seed % 2,
        "render_resolution_x": 960, "render_resolution_y": 540}}
    use_spectator = normal_speed and not overhead and until_frame is None
    env = football.create_environment(**env_options, render=not overhead and not use_spectator)
    spectator = None
    if normal_speed:
        difficulty = {"11_vs_11_stochastic":"medium","11_vs_11_easy_stochastic":"easy",
                      "11_vs_11_hard_stochastic":"hard"}.get(scenario,scenario)
        label = f"Inkling 2 Mini    |    11v11    |    {difficulty.title()} CPU"
    else:
        label = f"{scenario.replace('_', ' ')}  /  Round {int(path.parent.name.split('-')[1])}  /  Seed {seed}"
    if overhead:
        from render_comparison import panel
        label = f"Inkling 2 Mini vs. {difficulty.title()} CPU"
        action_keys = {action: key for key, action in keys_for(*options(features)).items()}

    def write_frame(obs, action, end_label=None):
        if overhead:
            frame = panel(obs, label, action_keys[action])
            if end_label:
                cv2.putText(frame, end_label, (485, 58), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (242, 245, 241), 1, cv2.LINE_AA)
            raw = frame.tobytes()
            for _ in range(10 if end_label else 1):
                pipe.write(raw)
        else:
            frame_label = label
            if normal_speed:
                minute, second = divmod(min(90*60, round(tick*90*60/3000)), 60)
                frame_label += f"    |    {minute:02d}:{second:02d}"
            video_frame(obs, frame_label, action, end_label, pipe, normal_speed)

    try:
        obs = env.reset()[0]
        if use_spectator:
            spectator = football.create_environment(**env_options, render=True)
            camera_obs = spectator.reset()[0]

        def with_camera(obs):
            nonlocal camera_obs
            if spectator is None:
                return obs
            expected = state(obs, game["view"], features)
            if state(camera_obs, game["view"], features) != expected:
                # A rendered restart can advance differently from the headless match.
                spectator.set_state(env.get_state())
                spectator.disable_render()
                spectator.render("rgb_array")
                camera_obs = spectator.unwrapped.observation()[0]
                if state(camera_obs, game["view"], features) != expected:
                    raise ValueError(f"Camera could not synchronize at step {tick}")
            return camera_obs

        action = "idle" if overhead else "ready"
        tick = 0
        done = False
        for i, row in enumerate(game["decisions"]):
            if tick != row["frame"] or state(obs, game["view"], features) != row["state"]:
                raise ValueError(f"Replay diverged from {path} at step {tick}")
            if until_frame is not None and tick >= until_frame:
                write_frame(obs, action, "Score")
                print(f"Verified opening through step {tick}, score {list(obs['score'])}", flush=True)
                return
            next_tick = (game["decisions"][i+1]["frame"] if i+1 < len(game["decisions"])
                         else game["frames"])
            while tick < next_tick:
                if done:
                    raise ValueError(f"Replay of {path} ended early at step {tick}")
                write_frame(with_camera(obs), action)
                at_decision = tick == row["frame"]
                action = row["action"]
                button = indices[action] if at_decision else 0
                observations, _, done, _ = env.step(button)
                obs = observations[0]
                if spectator is not None:
                    camera_obs = spectator.step(button)[0][0]
                tick += 1
        if bool(done) != game["finished"] or state(obs, game["view"], features) != game["final_state"]:
            raise ValueError(f"Replay final state differs from {path}")
        write_frame(with_camera(obs), action, "FINAL" if done else "LIMIT")
        print(f"Verified {path}: {tick} steps, score {game['score']}", flush=True)
    finally:
        if spectator is not None:
            spectator.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--overhead", action="store_true", help="Draw the headless match positions from above")
    parser.add_argument("--until-frame", type=int, help="Stop at the first saved decision at or after this frame")
    args = parser.parse_args()
    single = args.run.is_file()
    if (args.overhead or args.until_frame is not None) and not single:
        parser.error("Select one match file for these options")
    if args.until_frame is not None and args.until_frame <= 0:
        parser.error("--until-frame must be positive")
    folder = args.run.parent if single else args.run
    matches = [args.run] if single else sorted(folder.glob("round-*/match-*.json"))
    if not matches:
        parser.error("No saved matches in this run")
    config = json.loads((folder / ("settings.json" if single else "config.json")).read_text())
    with TemporaryDirectory(dir=folder) as temp:
        movie = Path(temp) / "gameplay.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x450" if args.overhead else "960x612",
                   "-r", "10" if single else "25", "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast" if single else "fast",
                   "-crf", "20", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as pipe:
                for path in matches:
                    replay(path, config["scenario"], pipe, normal_speed=single,
                           overhead=args.overhead, until_frame=args.until_frame)
        if encoder.returncode:
            raise RuntimeError(f"ffmpeg exited with status {encoder.returncode}")
        suffix = "-overhead" if args.overhead else ""
        if args.until_frame is not None:
            suffix += f"-opening-{args.until_frame}"
        movie.replace(folder / f"{args.run.stem}{suffix}.mp4" if single else folder / "gameplay.mp4")


if __name__ == "__main__":
    main()
