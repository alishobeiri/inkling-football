"""Replay a scoring turnover under the recorded player and the two experimental prompts."""
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from test_transition_handoff import SOURCE, OUT, settings
from test_restart_flight import ROOT, CACHE, SCENARIO
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from sampling_protocol import policy_id

SEED = 1794548319
START = 1587
TICKS = 185


def replay():
    import cv2
    import numpy as np
    from football_loop import football, state
    from render_restart_drop import text, WHITE, GOLD
    game = load_match(SOURCE / f"match-{SEED}.json")
    rows = game["decisions"]
    checkpoint = (SOURCE/"sampler-checkpoint.txt").read_text().strip()
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro", uri=True)

    @lru_cache(maxsize=4096)
    def reply(system, observation):
        data = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                          (policy_id(checkpoint,system), observation)).fetchone()
        if data:
            return json.loads(data[0])["key"]
        print(json.dumps([system,observation]),flush=True)
        return json.loads(input())

    captures = {}
    results = {}
    setup = dict(game_engine_random_seed=SEED,episode_number=SEED%2,render_resolution_x=960,render_resolution_y=540)
    for mode in ("original","steer","switch"):
        fs = settings(mode)
        name, ids, _ = native_controls(*options(fs))
        buttons = {k:ids[v] for k,v in keys_for(*options(fs)).items()}
        config = dict(env_name=SCENARIO,representation="raw",other_config_options=dict(action_set=name,**setup))
        env = football.create_environment(**config)
        cam = None
        frames = []
        trace = []
        first_regain = None
        try:
            obs = env.reset()[0]
            for r in rows[:START-4]:
                obs = env.step(buttons[r["reply"]])[0][0]
            if mode in ("original","switch"):
                cam = football.create_environment(**config,render=True)
                cam.reset()
                cam.set_state(env.get_state())
                cam.disable_render()
                cam.render("rgb_array")
            history = rows[:START-4].copy()
            g = dict(game, features=fs, decisions=history)
            for t in range(START-4, START+TICKS+1):
                s = state(obs,12,fs)
                if t <= START or mode == "original":
                    assert s == rows[t]["state"]
                r = dict(state=s, frame=t)
                history.append(r)
                if t < START:
                    k = rows[t]["reply"]
                else:
                    system, msg = messages_at(g,t)
                    k = reply(system["content"],msg["content"])
                    if mode == "original":
                        assert k == rows[t]["reply"]
                r.update(reply=k,action=keys_for(*options(fs))[k])
                if first_regain is None and t >= START and s["possession"][0] == 0 and s["mode"] == "normal":
                    first_regain = t-START
                trace.append(dict(tick=t,button=k,shirt=s["active"],score=s["score"],side=s["possession"][0],
                                  mode=s["mode"]))
                if cam is not None:
                    obs_cam = cam.unwrapped.observation()[0]
                    if state(obs_cam,12,fs) != s:
                        cam.set_state(env.get_state())
                        cam.disable_render()
                        cam.render("rgb_array")
                        obs_cam = cam.unwrapped.observation()[0]
                    assert state(obs_cam,12,fs) == s
                    picture = cv2.cvtColor(obs_cam["frame"][64:],cv2.COLOR_RGB2BGR)
                    frames.append(cv2.resize(picture,(592,292),interpolation=cv2.INTER_AREA))
                if t != START+TICKS:
                    obs = env.step(buttons[k])[0][0]
                    if cam is not None:
                        cam.step(buttons[k])
        finally:
            if cam is not None:
                cam.close()
            env.close()
        results[mode] = dict(regained_after_ticks=first_regain,trace=trace)
        captures[mode] = frames
    db.close()
    dest = OUT/"case-7"
    dest.mkdir(exist_ok=True)
    save(dest/"branches.json",dict(seed=SEED,turnover_tick=START,results=results))
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        video = Path(tmp)/"clip.mp4"
        args = ["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1232x492","-r","20","-i","pipe:0",
                "-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(video)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder,encoder.stdin as sink:
            for j in range(len(captures["original"])):
                im=np.full((492,1232,3),(26,32,27),np.uint8)
                dt=j-4
                text(im,"Losing the ball with sprint held",15,38,.91,WHITE,2)
                text(im,f"Turnover {dt/10:+.1f} s",1001,37,.65)
                for col,mode in enumerate(("original","switch")):
                    x=15+col*611
                    frame=captures[mode][j]
                    rec=results[mode]["trace"][j]
                    text(im,("Recorded match","Same turnover with switch available")[col],x,75,.67)
                    im[92:384,x:x+592]=frame
                    act=keys_for(*options(settings_for_caption))[rec["button"]].replace("_"," ")
                    text(im,f"Controlled #{rec['shirt']}     Button: {act}",x,420,.63,GOLD)
                    team = {0:"Inkling ball",1:"Opponent ball",-1:"Loose ball"}[rec["side"]]
                    text(im,f"Inkling {rec['score'][0]} - {rec['score'][1]} CPU     {team}",x,456,.63,WHITE)
                sink.write(im.tobytes()*(22 if dt in (0,179,TICKS) else 5 if 0<dt<8 else 2))
        if encoder.returncode:
            raise RuntimeError("Turnover video encoding failed")
        video.replace(dest/"turnover.mp4")


if __name__ == "__main__":
    if "--engine" in sys.argv:
        settings_for_caption = dict(defensive_switch={})
        with simulator_slot(interactive=True):
            replay()
    else:
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env")
        checkpoint=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
        cache=DecisionCache(CACHE,"",checkpoint)
        with subprocess.Popen([str(ROOT/".football/bin/python"),__file__,"--engine"],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,text=True,bufsize=1) as child:
            for line in child.stdout:
                system,observation=json.loads(line)
                child.stdin.write(json.dumps(cache.choose(observation,system))+"\n")
                child.stdin.flush()
        if child.returncode:
            raise SystemExit(child.returncode)
