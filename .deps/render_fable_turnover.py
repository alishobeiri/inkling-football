"""Render a verified scoring turnover next to its single-button intervention in the native game."""
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import subprocess
import tempfile

import cv2
import numpy as np

from branch_fable_turnovers import CACHE,DEST,SOURCE,SCENARIO,keys_for,native_controls,options,simulator_slot
from football_loop import football,state
from match_store import load_match
from player_context import messages_at
from render_restart_drop import text, WHITE, GOLD
from sampling_protocol import policy_id

SEED, TICK = 638326240, 2678


def capture(g,mode,case):
    fs,rows = g["features"],g["decisions"]
    game = dict(g)
    cp = (SOURCE/"sampler-checkpoint.txt").read_text().strip()
    names,idx,_ = native_controls(*options(fs))
    buttons = {k:idx[v] for k,v in keys_for(*options(fs)).items()}
    config = dict(env_name=SCENARIO,representation="raw",other_config_options=dict(
        game_engine_random_seed=SEED,episode_number=SEED%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)

    @lru_cache(maxsize=512)
    def lookup(system,prompt):
        row = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),prompt)).fetchone()
        return json.loads(row[0])["key"]

    env = football.create_environment(**config)
    cam = None
    shots = []
    observations = []
    first_key = case["plans"][mode]
    try:
        obs = env.reset()[0]
        for r in rows[:TICK-5]:
            obs = env.step(idx[r["action"]])[0][0]
        cam = football.create_environment(**config,render=True)
        cam.reset()
        cam.set_state(env.get_state())
        cam.disable_render()
        cam.render("rgb_array")
        history = rows[TICK-95:TICK-5]
        for t in range(TICK-5,TICK+201):
            st = state(obs,12,fs)
            if mode=="recorded" or t<=TICK:
                assert st==rows[t]["state"]
            view = cam.unwrapped.observation()[0]
            if state(view,12,fs)!=st:
                cam.set_state(env.get_state())
                cam.disable_render()
                cam.render("rgb_array")
                view = cam.unwrapped.observation()[0]
            assert state(view,12,fs)==st
            pic = cv2.resize(cv2.cvtColor(view["frame"][68:],cv2.COLOR_RGB2BGR),(600,295),interpolation=cv2.INTER_AREA)
            shots.append(pic)
            observations.append(st)
            if t==TICK+200:
                break
            game["decisions"]=history+[dict(state=st,frame=t)]
            a,b = messages_at(game,len(history))
            k = first_key if mode!="recorded" and t==TICK else lookup(a["content"],b["content"])
            if mode=="recorded" or t<TICK:
                assert k==rows[t]["reply"]
            history=(history+[dict(state=st,frame=t,reply=k)])[-90:]
            obs=env.step(buttons[k])[0][0]
            cam.step(buttons[k])
    finally:
        if cam:
            cam.close()
        env.close()
        db.close()
    expected=case["outcomes"][first_key]
    states=observations[5:]
    original=states[0]["score"]
    assert [[j,s["score"]] for j,s in enumerate(states[1:],1) if s["score"]!=states[j-1]["score"]]==expected["goals"]
    assert next(j for j,s in enumerate(states) if s["mode"]=="normal" and s["possession"][0]==0)==expected["regain"]
    assert states[-1]["score"][1]-original[1]==expected["ga"]
    return list(zip(shots,observations))


def main():
    g=load_match(SOURCE/f"match-{SEED}.json")
    case=next(c for c in json.loads((DEST/f"seed-{SEED}.json").read_text())["records"] if c["tick"]==TICK)
    assert case["plans"]["recorded"]=="5" and case["plans"]["turn"]=="8"
    with simulator_slot(interactive=True):
        paths=[capture(g,m,case) for m in ("recorded","turn")]
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        dest=Path(tmp)/"clip.mp4"
        args=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x520","-r","20","-i","pipe:0",
              "-an","-c:v","libx264","-crf","18","-threads","2","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
            for j,views in enumerate(zip(*paths)):
                im=np.full((520,1240,3),(26,33,29),np.uint8)
                dt=j-5
                text(im,"One button after losing the ball",15,37,.92,WHITE,2)
                text(im,f"Medium 11v11    {dt/10:+.1f} s",924,35,.65)
                for col,(frame,s) in enumerate(views):
                    x=15+col*613
                    text(im,("Recorded match","Same state, turn toward the ball")[col],x,77,.73)
                    im[92:387,x:x+600]=frame
                    if dt<0:
                        note="Before the interception"
                    elif dt<7:
                        note=("Idle keeps right and sprint held","Press up toward the ball")[col]
                    elif col and dt>=65:
                        note="Inkling won possession back at 6.5 s"
                    elif not col and dt>=177:
                        note="Opponent scored at 17.7 s"
                    else:
                        side,shirt=s["possession"]
                        note="Loose ball" if side<0 else f"{'Inkling' if side==0 else 'Opponent'} in possession, #{shirt}"
                    text(im,note,x,425,.64,GOLD)
                    text(im,f"Inkling {s['score'][0]} - {s['score'][1]} CPU      Controlled #{s['active']}",x,456,.56)
                text(im,"Only the first button changes. The same hosted Inkling player chooses every subsequent action.",15,500,.58)
                pipe.write(im.tobytes()*(18 if dt in (0,65,177,200) else 5 if dt<7 else 2))
        if enc.returncode:
            raise RuntimeError("Video encoding failed")
        dest.replace(DEST/"same-turnover.mp4")


if __name__=="__main__":
    main()
