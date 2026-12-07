"""Show a recorded goal and a hypothetical first direction from exactly the same native state."""
from functools import lru_cache
import json
from math import dist
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import cv2
import numpy as np

from audit_running_balls import fixtures as archives
from branch_box_approach import CACHE, HORIZON, ROOT, SCENARIO
from evaluate_inkling import simulator_slot
from football_loop import football,state
from learn_carrier_turn import OUT
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import KEY_TO_ACTION,messages_at
from render_restart_drop import text,WHITE,GOLD
from sampling_protocol import policy_id
from tactical_context import xy

SEED,TICK,TURN = 11101,1449,"8"


def capture(g,path,case,m,tick=TICK):
    rows,fs = g["decisions"],g["features"]
    name,ids,_ = native_controls(*options(fs))
    actions = keys_for(*options(fs))
    cp = (path.parent/"sampler-checkpoint.txt").read_text().strip()
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=1024)
    def cached(a,b):
        r = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
        return json.loads(r[0])["key"]
    seed = g["seed"]
    setup = dict(env_name=SCENARIO,representation="raw",other_config_options=dict(game_engine_random_seed=seed,
                 episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
    env = football.create_environment(**setup)
    cam = None
    captures = []
    regain = None
    phase = True
    try:
        obs = env.reset()[0]
        for r in rows[:tick-6]:
            obs = env.step(ids[r["action"]])[0][0]
        cam = football.create_environment(**setup,render=True)
        cam.reset()
        cam.set_state(env.get_state())
        cam.disable_render()
        cam.render("rgb_array")
        history = rows[max(0,tick-90):tick].copy()
        original = rows[tick]["state"]
        for t in range(tick-6,tick+HORIZON+1):
            s = state(obs,12,fs)
            if m=="usual" or t<=tick:
                assert s==rows[t]["state"]
            if t>tick and phase:
                if s["score"]!=original["score"] or s["mode"]!="normal":
                    phase=False
                elif s["possession"][0]==0:
                    regain,phase=t-tick,False
            if t < tick or m=="usual":
                key = rows[t]["reply"]
            elif t == tick+HORIZON:
                key = "5"
            else:
                history.append(dict(frame=t,state=s))
                if t == tick:
                    key = m
                else:
                    a,b = messages_at(dict(g,decisions=history),len(history)-1)
                    key = cached(a["content"],b["content"])
                history[-1].update(reply=key,action=actions[key])
            view = cam.unwrapped.observation()[0]
            if state(view,12,fs)!=s:
                cam.set_state(env.get_state())
                cam.disable_render()
                cam.render("rgb_array")
                view = cam.unwrapped.observation()[0]
            assert state(view,12,fs)==s
            frame = cv2.resize(cv2.cvtColor(view["frame"][66:],cv2.COLOR_RGB2BGR),(600,295),interpolation=cv2.INTER_AREA)
            captures.append((s,key,frame))
            if t<tick+HORIZON:
                obs=env.step(ids[actions[key]])[0][0]
                cam.step(ids[actions[key]])
        assert s["score"][1]-original["score"][1]==case["outcomes"][m]["ga"]
        assert regain==case["outcomes"][m]["regain"]
    finally:
        if cam:
            cam.close()
        env.close()
        db.close()
    return captures


def main():
    path = next(p for p in archives() if p.name==f"match-{SEED}.json")
    g = load_match(path)
    record = json.loads((OUT/"train"/f"seed-{SEED}.json").read_text())
    case = next(c for c in record["records"] if c["tick"]==TICK)
    assert case["outcomes"]["usual"]["ga"]==1 and case["outcomes"][TURN]["ga"]==0
    with simulator_slot(interactive=True):
        streams = [capture(g,path,case,k) for k in ("usual",TURN)]
    first = streams[0][6][0]
    goal = next(i for i,(s,_,_) in enumerate(streams[0]) if s["score"][1]>first["score"][1])
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        file = Path(tmp)/"duel.mp4"
        args = ["ffmpeg","-v","error","-f","rawvideo","-s","1240x504","-pix_fmt","bgr24","-r","20","-i","pipe:0",
                "-an","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-threads","2","-movflags","+faststart",str(file)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as enc,enc.stdin as sink:
            for j,pair in enumerate(zip(*streams)):
                if j>max(goal+2,28):
                    break
                panel = np.full((504,1240,3),(28,34,29),np.uint8)
                text(panel,"One defensive step, replayed two ways",16,38,.95,WHITE,2)
                text(panel,"Medium 11v11",1040,35,.66)
                for x,(s,k,im),label in zip((14,627),pair,("Recorded match","Alternate first button")):
                    text(panel,label,x,82,.78,GOLD,2)
                    panel[100:395,x:x+600]=im
                    text(panel,f"Inkling {s['score'][0]} - {s['score'][1]} CPU     Controlled #{s['active']}",x,428,.70,WHITE,2)
                    side,n=s["possession"]
                    ball="Ball loose" if side<0 else f"Our #{n} has the ball" if side==0 else f"Their #{n} has the ball"
                    btn=actions_label(k)
                    text(panel,f"Button: {btn}     {ball}",x,471,.65)
                sink.write(panel.tobytes()*(28 if j in (0,6,goal) else 4))
        if enc.returncode:
            raise RuntimeError("Video encoding failed")
        file.replace(OUT/"one-step-replay.mp4")
    save(OUT/"one-step-replay.json",dict(seed=SEED,tick=TICK,shirt=first["active"],usual=case["observed"],alternate=TURN,
         original_goal_after_ticks=goal-6,alternate_regain_ticks=case["outcomes"][TURN]["regain"],
         initial_distance=round(dist(xy(first["ball"]),xy(first["ours"][first["active"]]))*54.4,2)))


def actions_label(k):
    return KEY_TO_ACTION.get(k,"switch" if k=="w" else k).replace("_"," ")


if __name__ == "__main__":
    main()
