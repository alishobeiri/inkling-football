"""Render the same medium free kick with and without the forecast shown to the outfielder."""
from pathlib import Path
import json
import subprocess
import tempfile
import cv2
import numpy as np
from branch_restart_flight import CENTRAL,PROJECT,OUT,SCENARIO,simulator_slot
from football_loop import football,state
from match_store import load_match
from phase_controls import native_controls,options,keys_for
from player_context import KEY_TO_ACTION
from restart_flight import flight_features,launch,parameters
from test_restart_flight import config

SEED=10049
WHITE=(242,245,241);GOLD=(125,216,238)
def text(im,s,x,y,size=.58,c=WHITE,w=1):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,w,cv2.LINE_AA)

def capture(g,event,mode):
    cfg=config(mode);names,idx,_=native_controls(*options(cfg));keys={k:idx[v] for k,v in keys_for(*options(cfg)).items()}
    setup=dict(env_name=SCENARIO,representation="raw",other_config_options=dict(game_engine_random_seed=SEED,episode_number=SEED%2,
               action_set=names,render_resolution_x=960,render_resolution_y=540))
    env=football.create_environment(**setup);cam=None;images=[]
    start=event["restart"]-3;after_score=0;rows=g["decisions"]
    try:
        obs=env.reset()[0]
        for r in rows[:start]:obs=env.step(idx[r["action"]])[0][0]
        cam=football.create_environment(**setup,render=True);cam.reset();cam.set_state(env.get_state());cam.disable_render();cam.render("rgb_array")
        for t in range(start,event["tick"]+46):
            if t<event["tick"]:k=rows[t]["reply"]
            else:k=event["outcomes"][mode]["buttons"][t-event["tick"]]
            s=state(obs,12,cfg);before=g["decisions"][event["tick"]]["state"]["score"]
            if mode=="usual" or t<=event["tick"]:assert s==rows[t]["state"]
            view=cam.unwrapped.observation()[0]
            if state(view,12,cfg)!=s:
                cam.set_state(env.get_state());cam.disable_render();cam.render("rgb_array");view=cam.unwrapped.observation()[0]
            assert state(view,12,cfg)==s
            pic=cv2.resize(cv2.cvtColor(view["frame"][68:],cv2.COLOR_RGB2BGR),(600,295),interpolation=cv2.INTER_AREA)
            if s["score"]!=before and mode=="usual" and images:
                pic=images[-1][0]
            n=s["active"];dt=t-event["tick"]
            if dt<0:status="Their free kick"
            elif mode=="usual":
                status="Their #9 receives in shooting range" if dt>=28 else "Long ball toward our box"
                if s["score"][1]>before[1]:status="Goal to the opponent"
            else:
                status="Our #2 reaches the ball first" if dt>=event["outcomes"][mode]["regain"] else "Tracking the drop"
            images.append((pic,status,n,k,s))
            obs=env.step(keys[k])[0][0];cam.step(keys[k])
        assert images[-1][-1]["score"][1]-before[1]==(1 if mode=="usual" else 0)
    finally:
        if cam:cam.close()
        env.close()
    return images

def main():
    g=load_match(CENTRAL/"confirmation/usual"/f"match-{SEED}.json")
    c=next(e for e in json.loads((OUT/"development"/f"seed-{SEED}.json").read_text())["events"] if e["outcomes"]["usual"]["goal_before_regain"])
    assert c["outcomes"]["meet"]["first_owner"]==0 and c["outcomes"]["meet"]["first_shirt"]==2
    with simulator_slot(interactive=True):clips=[capture(g,c,m) for m in ("usual","meet")]
    with tempfile.TemporaryDirectory(dir=PROJECT) as tmp:
        dest=Path(tmp)/"clip.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x486","-r","20","-i","pipe:0","-an","-c:v","libx264","-crf","18","-threads","2","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as sink:
            for j,frames in enumerate(zip(*clips)):
                im=np.full((486,1240,3),(26,33,29),np.uint8)
                text(im,"Defending a long free kick",16,38,.95,WHITE,2)
                text(im,"Same medium 11v11 restart",888,37,.66)
                for col,(frame,caption,n,k,s) in enumerate(frames):
                    x=13+col*613; text(im,("Original player","Inkling sees the predicted drop")[col],x,77,.73)
                    im[94:389,x:x+600]=frame;text(im,caption,x,426,.68,GOLD)
                    text(im,f"Inkling {s['score'][0]} - {s['score'][1]} CPU      Controlled #{n}      "+KEY_TO_ACTION[k].replace("_"," "),x,461,.55)
                sink.write(im.tobytes()*(25 if j in (3,len(clips[0])-1) else 3))
        if enc.returncode:raise RuntimeError("Failed to encode")
        dest.replace(PROJECT/"same-free-kick.mp4")

if __name__=="__main__":main()
