"""Show the forked native replays of tracking a runner or pressing the passer."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from branch_runner_or_carrier import LATEST, OUT, SCENARIO, SPAN
from evaluate_inkling import simulator_slot
from football_loop import football, state
from match_store import load_match
from phase_controls import keys_for, native_controls, options
from render_restart_drop import GOLD, WHITE, text

SEED = 247508880


def capture(g, event, mode):
    rows, start = g["decisions"], event["tick"]
    fs = dict(g["features"], mark_or_press={})
    name, ids, _ = native_controls(*options(fs))
    keys = {k:ids[a] for k,a in keys_for(*options(fs)).items()}
    setup = dict(env_name=SCENARIO, representation="raw", other_config_options=dict(
        game_engine_random_seed=SEED, episode_number=SEED%2, action_set=name, render_resolution_x=960,render_resolution_y=540))
    env = football.create_environment(**setup)
    cam, frames = None, []
    branch = event["outcomes"][mode]
    try:
        obs = env.reset()[0]
        for r in rows[:start-4]:
            obs = env.step(ids[r["action"]])[0][0]
        cam = football.create_environment(**setup,render=True)
        cam.reset()
        cam.set_state(env.get_state())
        cam.disable_render()
        cam.render("rgb_array")
        for t in range(start-4,start+SPAN):
            s = state(obs,12,fs)
            if t <= start:
                assert s == rows[t]["state"]
            view = cam.unwrapped.observation()[0]
            if state(view,12,fs) != s:
                cam.set_state(env.get_state())
                cam.disable_render()
                cam.render("rgb_array")
                view = cam.unwrapped.observation()[0]
            assert state(view,12,fs) == s
            pic = cv2.resize(cv2.cvtColor(view["frame"][64:],cv2.COLOR_RGB2BGR),(600,295),interpolation=cv2.INTER_AREA)
            key = rows[t]["reply"] if t < start else branch["buttons"][t-start]
            frames.append((s,key,pic))
            obs = env.step(keys[key])[0][0]
            cam.step(keys[key])
        final = state(obs,12,fs)["score"]
        assert final[1]-rows[start]["state"]["score"][1] == branch["ga"]
    finally:
        if cam:
            cam.close()
        env.close()
    return frames


def pitch(canvas,x,s,shirt):
    # The raw vertical coordinates span -0.42 to +0.42 for a full pitch.
    y, w, h = 420, 215, 110
    def project(p):
        return x+round((p[0]+1)*w/2), y+round((p[1]+.42)*h/.84)
    cv2.rectangle(canvas,(x,y),(x+w,y+h),(54,83,56),-1)
    cv2.rectangle(canvas,(x,y),(x+w,y+h),(154,173,156),1)
    cv2.line(canvas,(x+w//2,y),(x+w//2,y+h),(142,161,143),1)
    for side,color in (("ours",(224,173,91)),("theirs",(127,130,219))):
        for p,on in zip(s[side],s[side+"_active"]):
            if on:
                cv2.circle(canvas,project(p),2,color,-1,cv2.LINE_AA)
    here = project(s["ours"][s["active"]])
    mark = project(s["theirs"][shirt])
    cv2.circle(canvas,here,5,(240,194,105),2,cv2.LINE_AA)
    cv2.circle(canvas,mark,5,(99,115,255),2,cv2.LINE_AA)
    cv2.circle(canvas,project(s["ball"]),3,WHITE,-1,cv2.LINE_AA)


if __name__ == "__main__":
    event = json.loads((OUT/"illustration"/f"seed-{SEED}.json").read_text())["records"][0]
    original = json.loads((OUT/"goals"/f"seed-{SEED}.json").read_text())["records"][0]
    for m,o in original["outcomes"].items():
        assert all(o[k] == event["outcomes"][m][k] for k in o)
    game = load_match(LATEST/f"match-{SEED}.json")
    start, runner = event["tick"], event["facts"]["runner"]
    carrier = game["decisions"][start]["state"]["possession"][1]
    with simulator_slot(interactive=True):
        both = [capture(game,event,m) for m in ("mark","press")]
    assert both[0][4][0] == both[1][4][0]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp)/"clip.mp4"
        args = ["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x554","-r","20",
                "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","17","-pix_fmt","yuv420p",
                "-movflags","+faststart",str(dest)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as enc, enc.stdin as pipe:
            for j,pair in enumerate(zip(*both)):
                im = np.full((554,1240,3),(27,33,28),np.uint8)
                text(im,"One defender, two options",16,39,.96,WHITE,2)
                text(im,"Same position   |   First second scripted, then Inkling plays",607,37,.62)
                for col,(s,key,pic) in enumerate(pair):
                    x = 14+col*612
                    title = f"Track their #{runner}" if col == 0 else f"Press their #{carrier} on the ball"
                    text(im,title,x,81,.79,GOLD,2)
                    im[99:394,x:x+600] = pic
                    pitch(im,x,s,runner)
                    text(im,f"Our goal to the left     {s['score'][0]} - {s['score'][1]}",x+233,438,.62,WHITE,2)
                    text(im,f"Blue ring   controlled #{s['active']}",x+233,469,.60)
                    text(im,f"Red ring    their #{runner}",x+233,497,.60)
                    text(im,"White dot   ball",x+233,525,.60)
                pipe.write(im.tobytes()*(20 if j==4 else 2))
        if enc.returncode:
            raise RuntimeError("Could not encode the two replays")
        dest.replace(OUT/"track-or-press.mp4")
