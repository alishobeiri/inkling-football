"""Render the two recorded action sequences for a confirmed native offside from the same state."""
from pathlib import Path
import json
import subprocess
import cv2
import numpy as np
from replay_onside_choice import SOURCE, OUT
from phase_controls import native_controls, options, keys_for
from football_loop import football, state
from match_store import load_match

def track(mode, records):
    g=load_match(SOURCE);fs=g["features"]
    name,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    opts=dict(env_name=json.loads((SOURCE.parent/"settings.json").read_text())["scenario"],representation="raw",
        other_config_options=dict(game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,action_set=name,
                                  render_resolution_x=960,render_resolution_y=540))
    core=football.create_environment(**opts)
    camera=None
    images=[]
    try:
        raw=core.reset()[0]
        for row in g["decisions"][:records[0]["tick"]]:
            raw=core.step(ids[row["action"]])[0][0]
        camera=football.create_environment(**opts,render=True)
        camera.reset();camera.set_state(core.get_state());camera.disable_render();camera.render("rgb_array")
        for r in records:
            s=state(raw,12,fs)
            assert s["mode"]==r["mode"] and s["possession"]==r["possession"]
            v=camera.unwrapped.observation()[0]
            if state(v,12,fs)!=s:
                camera.set_state(core.get_state());camera.disable_render();camera.render("rgb_array")
                v=camera.unwrapped.observation()[0]
            assert state(v,12,fs)==s
            frame=cv2.cvtColor(v["frame"],cv2.COLOR_RGB2BGR)
            images.append(cv2.resize(frame,(600,338),interpolation=cv2.INTER_AREA))
            action=ids[keys[r["key"]]]
            raw=core.step(action)[0][0]
            camera.step(action)
    finally:
        if camera:camera.close()
        core.close()
    return images

if __name__=="__main__":
    record=json.loads((OUT/"early-redirect/seed-15805.json").read_text())["records"][0]
    modes=("usual","guard")
    tracks=[track(m,record["branches"][m]) for m in modes]
    dest=OUT/"offside-at-contact.mp4"
    tmp=dest.with_suffix(".partial.mp4")
    def put(img,txt,x,y,size=.63):
        cv2.putText(img,txt,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(238,241,238),1,cv2.LINE_AA)
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1240x484","-r","10","-i","pipe:0",
                           "-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for j in range(36):
            tick=record["start"]+j
            im=np.full((484,1240,3),(32,38,33),np.uint8)
            put(im,"When does the pass become offside?",15,37,.95)
            put(im,"Hard 11v11   |   Half speed",916,36,.65)
            for x,title,frames in zip((14,626),("Original decision","Check the queued pass"),tracks):
                put(im,title,x,78,.72)
                im[96:434,x:x+600]=frames[j]
            if tick<27:captions=["#7 selects a short pass. #1 is still onside."]*2
            elif tick<33:captions=["#7 keeps aiming upfield at #1.","#7 redirects toward onside #10."]
            elif tick<39:captions=["Ball played forward toward #1.","Redirected ball in play."]
            elif tick<49:captions=["Offside. Free kick to the opponent.","Play continues."]
            else:captions=["Opponent restarts.","Opponent intercepts the redirected pass."]
            for x,t in zip((14,626),captions):put(im,t,x,466,.63)
            repetitions=12 if tick in (19,27,39,49) else 2
            sink.write(im.tobytes()*repetitions)
    if enc.returncode:raise RuntimeError("Video encode failed")
    tmp.replace(dest)
    print(dest)
