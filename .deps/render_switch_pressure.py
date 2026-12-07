"""Show the first input after the same native switch in both completed match replays."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from evaluate_inkling import simulator_slot
from football_loop import football, state
from match_store import load_match
from phase_controls import native_controls, options
from render_restart_drop import text, WHITE, GOLD
from verify_switch_pressure import OUT, PILOT, SCENARIO


def capture(mode, first, folder=OUT, seed=PILOT, frames_after=42):
    g = load_match(folder/mode/f"match-{seed}.json")
    fs, rows = g["features"], g["decisions"]
    action_set, ids, _ = native_controls(*options(fs))
    setup = dict(env_name=SCENARIO,representation="raw",other_config_options=dict(
        game_engine_random_seed=seed,episode_number=seed%2,action_set=action_set,
        render_resolution_x=960,render_resolution_y=540))
    env = football.create_environment(**setup)
    cam = None
    frames = []
    try:
        obs = env.reset()[0]
        for r in rows[:first-4]:
            obs = env.step(ids[r["action"]])[0][0]
        cam = football.create_environment(**setup, render=True)
        cam.reset()
        cam.set_state(env.get_state())
        cam.disable_render()
        cam.render("rgb_array")
        for t in range(first-4,first+frames_after):
            r = rows[t]
            s = state(obs,12,fs)
            assert s == r["state"]
            view = cam.unwrapped.observation()[0]
            if state(view,12,fs) != s:
                cam.set_state(env.get_state())
                cam.disable_render()
                cam.render("rgb_array")
                view = cam.unwrapped.observation()[0]
            assert state(view,12,fs) == s
            pic = cv2.resize(cv2.cvtColor(view["frame"][64:],cv2.COLOR_RGB2BGR),(600,295),interpolation=cv2.INTER_AREA)
            frames.append((s,r["action"],pic))
            obs = env.step(ids[r["action"]])[0][0]
            cam.step(ids[r["action"]])
    finally:
        if cam:
            cam.close()
        env.close()
    return frames


def main():
    pilot = json.loads((OUT/"native-pilot.json").read_text())
    first = pilot["first_frame"]
    with simulator_slot(interactive=True):
        both = [capture(m,first) for m in ("switch_only","pressure")]
    assert both[0][4][0] == both[1][4][0] and both[1][4][1] == "pressure"
    assert "pressure" not in both[0][5][0]["sticky"] and "pressure" in both[1][5][0]["sticky"]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp)/"clip.mp4"
        args = ["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x496","-r","20","-i","pipe:0",
                "-an","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-threads","2","-movflags","+faststart",str(path)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as enc, enc.stdin as pipe:
            for j,(a,b) in enumerate(zip(*both)):
                canvas = np.full((496,1240,3),(28,34,29),np.uint8)
                text(canvas,"The first button after a defensive switch",15,37,.95,WHITE,2)
                text(canvas,"Medium 11v11",1038,34,.68)
                for x, (s, action, pic), title in zip((13,626),(a,b),("Switch only","Switch, then Pressure")):
                    text(canvas,title,x,81,.79,GOLD,2)
                    canvas[99:394,x:x+600] = pic
                    label = action.replace("_"," ")
                    text(canvas,f"Controlled #{s['active']}     Button: {label}",x,427,.70,WHITE,2)
                    side, shirt = s["possession"]
                    ball = f"Our #{shirt} has the ball" if side==0 else f"Their #{shirt} has the ball" if side==1 else "Ball loose"
                    sticky = "Pressure held" if "pressure" in s["sticky"] else "Pressure off"
                    text(canvas,f"Before button: {sticky.lower()}     {ball}",x,466,.61)
                pipe.write(canvas.tobytes()*(26 if j in (3,4,5) else 4))
        if enc.returncode:
            raise RuntimeError("Video encoding failed")
        path.replace(OUT/"first-button-replay.mp4")


if __name__ == "__main__":
    main()
