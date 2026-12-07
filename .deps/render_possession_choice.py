"""Show both sides of a verified back-pass decision in the native 3-D match camera."""
import json
from pathlib import Path
import sqlite3
import subprocess

import cv2
import numpy as np

from probe_possession_choices import CACHE, OUT, ROOT
from football_loop import football,state
from match_store import load_match
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id

SEED,TICK=15265,488


def frames(game, path, record, mode):
    rows,fs=game["decisions"],game["features"]
    name,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    setup=dict(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
        other_config_options=dict(game_engine_random_seed=SEED,episode_number=SEED%2,action_set=name,
                                  render_resolution_x=960,render_resolution_y=540))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    core=football.create_environment(**setup)
    cam=None
    images=[]
    expected=record["outcomes"][mode]
    issued=dict(expected["issued"])
    first_loss=None
    receipt=None
    try:
        obs=core.reset()[0]
        start=TICK-14
        for row in rows[:start]:
            obs=core.step(ids[row["action"]])[0][0]
        cam=football.create_environment(**setup,render=True)
        cam.reset()
        cam.set_state(core.get_state())
        cam.disable_render()
        cam.render("rgb_array")
        history=rows[:start].copy()
        for tick in range(start,TICK+61):
            age=tick-TICK
            s=state(obs,12,fs)
            if age<=0 or mode=="usual":
                assert s==rows[tick]["state"]
            view=cam.unwrapped.observation()[0]
            if not np.allclose(view["ball"],obs["ball"]) or not np.allclose(view["left_team"],obs["left_team"]):
                cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
                view=cam.unwrapped.observation()[0]
            assert np.allclose(view["ball"],obs["ball"]) and np.allclose(view["left_team"],obs["left_team"])
            if age>0:
                team,shirt=s["possession"]
                if team==1 and first_loss is None:first_loss=age
                if team==0 and shirt!=8 and first_loss is None and receipt is None:receipt=(age,shirt)
            image=cv2.resize(cv2.cvtColor(view["frame"][50:,:,:],cv2.COLOR_RGB2BGR),(600,306),interpolation=cv2.INTER_AREA)
            images.append(image)
            if age==60:break
            history.append(dict(frame=tick,state=s))
            if age<0 or mode=="usual":key=rows[tick]["reply"]
            elif age in issued:key=issued[age]
            else:
                a,b=messages_at(dict(game,decisions=history),len(history)-1)
                saved=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a["content"]),b["content"])).fetchone()
                assert saved
                key=json.loads(saved[0])["key"]
            history[-1].update(reply=key,action=keys[key])
            obs=core.step(ids[keys[key]])[0][0]
            cam.step(ids[keys[key]])
        assert first_loss==expected["lost"]
        assert (receipt or (None,None))==(expected["received"],expected["recipient"])
        assert s["ball"][0]==expected["end_x"]
    finally:
        if cam:cam.close()
        core.close()
        db.close()
    return images


def text(im, value, x,y,size=.63, color=(233,240,236)):
    cv2.putText(im,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def main():
    folder=ROOT/"runs/hard-development/possession-routes/development/hard/usual"
    path=folder/f"match-{SEED}.json"
    game=load_match(path)
    case=next(r for r in json.loads((OUT/"development"/f"seed-{SEED}.json").read_text())["records"] if r["tick"]==TICK)
    assert case["cues"]["back"]==["4",3]
    tracks=[frames(game,path,case,m) for m in ("usual","back")]
    dst=OUT/"same-position-back-pass.mp4"
    tmp=dst.with_suffix(".partial.mp4")
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1240x442",
                           "-r","20","-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","17","-pix_fmt","yuv420p",
                           "-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for j,(left,right) in enumerate(zip(*tracks,strict=True)):
            age=j-14
            im=np.full((442,1240,3),(33,37,32),np.uint8)
            text(im,"A passing decision at midfield",14,35,.95)
            text(im,"Hard  |  11v11",1010,32,.65)
            text(im,"Recorded match",14,72,.7)
            text(im,"Same position, pass back",626,72,.7)
            im[86:392,14:614]=left
            im[86:392,626:1226]=right
            text(im,"Same opening" if age<0 else "#8 sprints forward" if age<31 else
                 "The ball runs loose" if age<41 else "Opponent #4 wins the ball",14,424)
            text(im,"Same opening" if age<0 else "#8 turns toward #3" if age<1 else
                 "#8 plays back to #3" if age<17 else "#3 receives" if age<29 else "Inkling keeps possession",626,424)
            sink.write(im.tobytes()*(16 if age in (0,17,41,60) else 2))
    if enc.returncode:raise RuntimeError("Video encoding failed")
    tmp.replace(dst)


if __name__=="__main__":
    main()
