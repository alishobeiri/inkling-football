"""Show the same free kick before and after the first-touch briefing."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from test_clearance_heading import ROOT,CONTROLS,RISK,SCENARIO
from football_loop import football,state
from match_store import load_match
from player_context import ACTION_KEYS

BASE=RISK/"rebound-touch"
START=2568
STOP=2589


def get_frames():
    source=load_match(CONTROLS[0]/"match-7369.json")
    rows=source["decisions"];cfg=source["features"]
    replay=json.loads((BASE/"recorded-clearance.json").read_text())
    setup=dict(env_name=SCENARIO,representation="raw",other_config_options=dict(
        game_engine_random_seed=7369,episode_number=1,action_set="default",render_resolution_x=960,render_resolution_y=540))
    env=football.create_environment(**setup);cam=None;out={}
    try:
        env.reset()
        for t in range(START):env.step(ACTION_KEYS.index(rows[t]["reply"]))
        snap=env.get_state();cam=football.create_environment(**setup,render=True);cam.reset()
        for mode in ("usual","apex"):
            trace={r["tick"]:r for r in replay[mode]["trace"]}
            env.set_state(snap);cam.set_state(snap);cam.disable_render();cam.render("rgb_array")
            frames=[];path=[]
            for t in range(START,STOP+1):
                raw=env.unwrapped.observation()[0];view=cam.unwrapped.observation()[0]
                if state(view,12,cfg)!=state(raw,12,cfg):
                    cam.set_state(env.get_state());cam.disable_render();cam.render("rgb_array");view=cam.unwrapped.observation()[0]
                s=state(raw,12,cfg);r=trace[t]
                assert s==state(view,12,cfg) and all(s[k]==r[k] for k in ("score","ball","possession"))
                # The spectator's announcement lingers when its engine state is
                # restored. Crop the entire banner and use the verified score below.
                camera=cv2.cvtColor(view["frame"][96:,48:912,:],cv2.COLOR_RGB2BGR)
                ball=np.asarray(raw["ball"][:2])*[54.4,83.6]
                if s["mode"]=="normal" and (s["score"][1]==0 or ball[0]<-50):path.append(ball)
                frames.append(dict(camera=cv2.resize(camera,(580,298)),ball=list(path),score=s["score"],k=r["reply"],
                                   defender=np.asarray(raw["left_team"][3])*[54.4,83.6],keeper=np.asarray(raw["left_team"][0])*[54.4,83.6]))
                idx=ACTION_KEYS.index(r["reply"]);env.step(idx);cam.step(idx)
            out[mode]=frames
    finally:
        if cam:cam.close()
        env.close()
    return out


def label(img,txt,at,scale=.57,color=(235,241,236),thickness=1):
    cv2.putText(img,txt,at,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)


def map_view(r):
    a=np.full((169,580,3),(56,83,47),np.uint8)
    def pt(p):return int(25+(p[0]+55)*17),int(82+p[1]*7)
    line=(168,182,154)
    cv2.line(a,(25,0),(25,169),line,1)
    cv2.line(a,(25,56),(25,108),(243,238,210),4)
    cv2.rectangle(a,pt((-55,-9.16)),pt((-49.5,9.16)),line,1)
    seq=np.array([pt(p) for p in r["ball"]],np.int32)
    if len(seq)>1:cv2.polylines(a,[seq],False,(238,236,221),2,cv2.LINE_AA)
    cv2.circle(a,pt(r["keeper"]),6,(232,174,119),-1,cv2.LINE_AA)
    cv2.circle(a,pt(r["defender"]),6,(127,224,164),-1,cv2.LINE_AA)
    if len(seq):cv2.circle(a,tuple(seq[-1]),4,(250,250,247),-1,cv2.LINE_AA)
    return a


if __name__=="__main__":
    frames=get_frames();dest=BASE/"first-touch-comparison.mp4"
    with tempfile.TemporaryDirectory(dir=BASE) as scratch:
        tmp=Path(scratch)/"video.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1184x626","-r","25","-i","pipe:0",
             "-an","-c:v","libx264","-preset","veryfast","-crf","19","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as pipe:
                for j in range(len(frames["usual"])):
                    im=np.full((626,1184,3),(28,34,30),np.uint8)
                    label(im,"Defending a bouncing free kick",(12,37),.96,thickness=2)
                    label(im,"Medium 11v11   /   Quarter speed",(847,34))
                    for x,mode,title in ((8,"usual","Original match"),(596,"apex","Same free kick, different movement input")):
                        r=frames[mode][j]
                        label(im,title,(x+3,73),.74,thickness=2)
                        im[87:385,x:x+580]=r["camera"]
                        im[391:560,x:x+580]=map_view(r)
                        key={"6":"turn upfield","h":"lofted pass","1":"move down-left","9":"move up-right","3":"move down-right",
                             "4":"move left","8":"move up","x":"release movement","5":"hold","7":"move up-left"}.get(r["k"],r["k"])
                        description=key
                        if j==len(frames["usual"])-1:
                            description="Franklin scores" if mode=="usual" else "Wide / goal kick"
                        label(im,f"Inkling {r['score'][0]} - {r['score'][1]} CPU     {description}",(x+3,588),.63)
                    label(im,"White trail = ball",(12,616),.53)
                    label(im,"Green = defender #3",(280,616),.53,(127,224,164))
                    label(im,"Blue = goalkeeper",(596,616),.53,(232,174,119))
                    for _ in range(10 if j<len(frames["usual"])-1 else 30):pipe.write(im.tobytes())
        if encoder.returncode:raise RuntimeError("Encoding failed")
        tmp.replace(dest)
    print(dest,flush=True)
