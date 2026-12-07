"""Replay the same risky regain, showing where the loft and the short pass actually went."""
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import cv2
import numpy as np

from football_loop import football,state
from regain_distribution import button
from render_restart_drop import text,GOLD,WHITE
from replay_risky_regains import CACHE,LATEST,OUT,SCENARIO,SPAN,keys_for,load_match,messages_at,native_controls,options,policy_id,simulator_slot

SEED=845291559


def capture(game,case,mode):
    i=case["tick"]
    hist=game["decisions"][:i].copy()
    fs=game["features"]
    names,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    cp=(LATEST/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    setup=dict(env_name=SCENARIO,representation="raw",other_config_options=dict(
        game_engine_random_seed=SEED,episode_number=SEED%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
    env=football.create_environment(**setup)
    cam=None
    out=[]
    try:
        obs=env.reset()[0]
        for r in hist:
            obs=env.step(ids[r["action"]])[0][0]
        first=state(obs,12,fs)
        assert first==game["decisions"][i]["state"]
        cam=football.create_environment(**setup,render=True)
        cam.reset()
        cam.set_state(env.get_state())
        cam.disable_render()
        cam.render("rgb_array")
        live=True
        actual=None
        for j in range(SPAN):
            s=state(obs,12,fs)
            hist.append(dict(state=s,frame=i+j))
            k=button(mode,j,s,first,case["facts"]) if live else None
            if k is None:
                live=False
                a,b=messages_at(dict(game,decisions=hist),len(hist)-1)
                rec=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                               (policy_id(cp,a["content"]),b["content"])).fetchone()
                assert rec is not None
                k=json.loads(rec[0])["key"]
            if j<8:
                assert k==case["outcomes"][mode]["buttons"][j]
            if j<64:
                view=cam.unwrapped.observation()[0]
                if state(view,12,fs)!=s:
                    cam.set_state(env.get_state())
                    cam.disable_render()
                    cam.render("rgb_array")
                    view=cam.unwrapped.observation()[0]
                assert state(view,12,fs)==s
                pic=cv2.resize(cv2.cvtColor(view["frame"][64:],cv2.COLOR_RGB2BGR),(600,295),interpolation=cv2.INTER_AREA)
                out.append((s,k,pic))
                cam.step(ids[keys[k]])
            hist[-1].update(reply=k,action=keys[k])
            obs=env.step(ids[keys[k]])[0][0]
            z=state(obs,12,fs)
            if actual is None and z["possession"]!=first["possession"] and z["possession"][0]!=-1:
                actual="opponent" if z["possession"][0]==1 else z["possession"][1]
                assert j+1==case["outcomes"][mode]["tick"]
        assert actual==case["outcomes"][mode]["other"]
        assert z["score"]==[first["score"][k]+case["outcomes"][mode][tag] for k,tag in ((0,"gf"),(1,"ga"))]
    finally:
        if cam:
            cam.close()
        env.close()
        db.close()
    return out


if __name__=="__main__":
    game=load_match(LATEST/f"match-{SEED}.json")
    cases=json.loads((OUT/"four-goals.json").read_text())["events"]
    case=next(r for r in cases if r["seed"]==SEED)
    assert case["outcomes"]["pass"]["other"]==case["facts"]["target"]==7
    with simulator_slot(interactive=True):
        both=[capture(game,case,m) for m in ("clear","pass")]
    assert both[0][0][0]==both[1][0][0]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest=Path(tmp)/"clip.mp4"
        args=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x502","-r","20","-i","pipe:0",
              "-an","-c:v","libx264","-threads","2","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
            for j,pair in enumerate(zip(*both)):
                im=np.full((502,1240,3),(27,33,28),np.uint8)
                text(im,"Our #4 wins it near the touchline",16,37,.91,WHITE,2)
                text(im,"Same first touch   |   Opening kick and aim set for each replay",586,36,.58)
                for col,(s,k,pic) in enumerate(pair):
                    m=("clear","pass")[col]
                    x=14+col*612
                    text(im,("Loft toward the wing","Short pass toward our #7")[col],x,83,.80,GOLD,2)
                    im[99:394,x:x+600]=pic
                    side,n=s["possession"]
                    owner=f"Our #{n} has the ball" if side==0 else f"Their #{n} has the ball" if side==1 else "Ball loose"
                    text(im,owner,x,433,.74,WHITE,2)
                    next_tick=case["outcomes"][m]["tick"]
                    label=(("An opponent reached it first","Our #7 reached it first")[col] if j>=next_tick else
                           "Opponent within a metre at the regain")
                    text(im,label,x,473,.66,GOLD if j>=next_tick else WHITE)
                pipe.write(im.tobytes()*(24 if j==0 else 3))
        if enc.returncode:
            raise RuntimeError("Video encoding failed")
        dest.replace(OUT/"clear-or-pass.mp4")
