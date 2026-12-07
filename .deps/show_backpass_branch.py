"""Compare the actual own goal with a single different hosted input in synchronized native replays."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from action_availability import INDEX
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_store import load_match
from player_context import KEY_TO_ACTION, messages_at
from replay_keeper_backpass import SOURCE
from test_keeper_backpass import OUT
from test_recent_play import config


def record(path, game, case, variant):
    tick = case["tick"]
    start, stop = tick-26, tick+50
    begin = start-1
    rows = game["decisions"]
    regular, responses = config("effective", "effects")
    regular["features"]["action_availability"] = "duplicate_only"
    start_key = case["outcomes"][variant]["opening"]
    setup = dict(env_name=SCENARIO, representation="raw", other_config_options=dict(
        game_engine_random_seed=game["seed"], episode_number=game["seed"]%2, action_set="default",
        render_resolution_x=960, render_resolution_y=540))
    core = football.create_environment(**setup)
    camera = None
    try:
        core.reset()
        camera = football.create_environment(**setup, render=True)
        camera.reset()
        for row in rows[:begin]:
            core.step(INDEX[row["reply"]])
        history = rows[begin-7:begin]
        received_at = tick + case["outcomes"]["one"]["first_other"]["ticks"]
        header = "Recorded play" if variant == "regular" else "One different button"
        cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","640x426",
               "-r","10","-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","17",
               "-preset","fast","-pix_fmt","yuv420p",str(path)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff, ff.stdin as sink:
            for t in range(begin, stop+1):
                obs = core.unwrapped.observation()[0]
                s = state(obs, 12, game["features"])
                if variant == "regular" or t <= tick:
                    assert s == rows[t]["state"]
                if t < tick:
                    key = rows[t]["reply"]
                elif t == tick:
                    key = start_key
                else:
                    regular["decisions"] = history + [dict(state=s)]
                    system, msg = messages_at(regular, len(history))
                    key = responses[system["content"]][msg["content"]]
                if t == received_at and variant == "one":
                    assert s["possession"] == [0,6]
                if t == case["goal_tick"] and variant == "regular":
                    assert s["score"] == [5,2]
                if t == begin:
                    camera.set_state(core.get_state())
                    camera.disable_render()
                    camera.render("rgb_array")
                if t >= start:
                    shot = camera.unwrapped.observation()[0]
                    if state(shot,12,game["features"]) != s:
                        camera.set_state(core.get_state())
                        camera.disable_render()
                        camera.render("rgb_array")
                        shot = camera.unwrapped.observation()[0]
                    assert state(shot,12,game["features"]) == s
                    screen = np.full((426,640,3),(28,32,29),np.uint8)
                    camera_crop = cv2.cvtColor(shot["frame"][60:],cv2.COLOR_RGB2BGR)
                    screen[42:362] = cv2.resize(camera_crop,(640,320),interpolation=cv2.INTER_AREA)
                    def write(text, x, y, scale, color):
                        cv2.putText(screen,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
                    white, accent = (242,245,242), (135,222,218)
                    write(header,15,28,.69,white)
                    write(f"Inkling {s['score'][0]} - {s['score'][1]} CPU",430,28,.58,white)
                    if t < tick:
                        note = "Same run into the box"
                    elif variant == "regular":
                        note = "Our #4 presses loft" if t < case["goal_tick"] else "The ball crosses our goal line"
                    else:
                        note = "Our #4 turns upfield" if t < received_at else "Our #6 received the ball"
                    write(note,15,387,.64,accent)
                    write(f"Controlled #{s['active']}    {KEY_TO_ACTION[key].replace('_',' ')}",15,411,.5,white)
                    sink.write(screen.tobytes()*(8 if t==tick or t==received_at else 1))
                history = (history+[dict(state=s,reply=key)])[-7:]
                core.step(INDEX[key])
                camera.step(INDEX[key])
        if ff.returncode:
            raise RuntimeError("Football replay encoding failed")
    finally:
        if camera:
            camera.close()
        core.close()


def main():
    cases = json.loads((OUT/"two-own-goal-branches.json").read_text())["examples"]
    case = next(c for c in cases if c["seed"]==763211557)
    game = load_match(SOURCE/f"match-{case['seed']}.json")
    with simulator_slot(interactive=True), tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder=Path(tmp)
        for variant in ("regular","one"):
            record(folder/f"{variant}.mp4",game,case,variant)
        dest=folder/"comparison.mp4"
        subprocess.run(["ffmpeg","-v","error","-y","-i",str(folder/"regular.mp4"),"-i",str(folder/"one.mp4"),
                        "-filter_complex","hstack=inputs=2","-an","-c:v","libx264","-threads","2",
                        "-crf","18","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)],check=True)
        dest.replace(OUT/"one-button-comparison.mp4")


if __name__ == "__main__":
    main()
