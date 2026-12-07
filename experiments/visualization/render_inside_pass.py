"""Compare the original cutback with the replay that reads the ball after release."""
from collections import Counter
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import cv2
import numpy as np
from replay_inside_runner import ROOT,REVIEW,OUT,SOURCE,configurations
from test_concession_briefings import briefing
from test_clearance_heading import CACHE
from football_loop import football,state
from match_store import load_match,save
from player_context import ACTION_KEYS,KEY_TO_ACTION,messages_at
from sampling_protocol import policy_id

SEED=561279840
GOAL=1625


def text(im,txt,x,y,size=.62):
    cv2.putText(im,txt,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(237,243,239),1,cv2.LINE_AA)


def main():
    g=load_match(REVIEW/f"match-{SEED}.json");rows=g["decisions"]
    recorded=next(r for r in json.loads((OUT/f"seed-{SEED}.json").read_text())["cases"] if r["kind"]=="reviewed goal" and r["anchor"]==GOAL)
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    base,tables=briefing("players-top20");cfg=configurations()
    setup=dict(env_name="11_vs_11_stochastic",representation="raw",other_config_options=dict(
        game_engine_random_seed=SEED,episode_number=SEED%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
    env=football.create_environment(**setup);cam=None;db=sqlite3.connect(CACHE)
    feeds={};trace={}
    try:
        env.reset();start=recorded["start"]
        for r in rows[:start]:env.step(ACTION_KEYS.index(r["reply"]))
        initial=env.get_state()
        cam=football.create_environment(**setup,render=True);cam.reset()
        for mode in ("usual","flight"):
            game=dict(base,features=cfg[mode]);hist=rows[start-12:start]
            env.set_state(initial);changes=[];feed=[];audit=[]
            for t in range(start,recorded["end"]):
                raw=env.unwrapped.observation()[0];s=state(raw,12,cfg[mode]);game["decisions"]=hist+[dict(state=s,frame=t)]
                a,b=messages_at(game,len(hist));sys=a["content"];q=b["content"]
                if sys not in tables:tables[sys]={}
                if q not in tables[sys]:
                    v=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,sys),q)).fetchone()
                    if v is None:raise RuntimeError(f"Missing hosted reply for recorded decision {t}")
                    tables[sys][q]=json.loads(v[0])["key"]
                k=tables[sys][q]
                if mode=="usual":assert rows[t]["state"]==s and rows[t]["reply"]==k
                guided=mode=="flight" and sys==cfg[mode]["inside_runner"]["system"]
                if guided:changes.append([t,k,q.split(" | ")[-1][0]])
                if t>=GOAL-65:
                    if t==GOAL-65 or state(cam.unwrapped.observation()[0],12,cfg[mode])!=s:
                        cam.set_state(env.get_state());cam.disable_render();cam.render("rgb_array")
                    view=cam.unwrapped.observation()[0]
                    assert state(view,12,cfg[mode])==s
                    camera=cv2.cvtColor(view["frame"][80:,:,:],cv2.COLOR_RGB2BGR)
                    feed.append((cv2.resize(camera,(576,276),interpolation=cv2.INTER_AREA),s,k,guided))
                    audit.append(dict(tick=t,score=s["score"],active=s["active"],owner=s["possession"],mode=s["mode"],ball=s["ball"],key=k,guided=guided))
                    cam.step(ACTION_KEYS.index(k))
                env.step(ACTION_KEYS.index(k));hist=(hist+[dict(state=s,reply=k,frame=t)])[-12:]
            expected=recorded["results"][mode]
            assert changes==expected["actions"] and list(env.unwrapped.observation()[0]["score"])==expected["score"]
            feeds[mode]=feed;trace[mode]=audit
    finally:
        if cam:cam.close()
        env.close();db.close()
    save(OUT/"cutback-trace.json",trace)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        movie=Path(tmp)/"cutback.mp4"
        cmd=["ffmpeg","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s","1184x448","-r","20","-i","pipe:0",
             "-an","-c:v","libx264","-crf","19","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc, enc.stdin as sink:
            for j,pair in enumerate(zip(feeds["usual"],feeds["flight"],strict=True)):
                im=np.full((448,1184,3),(30,35,32),np.uint8)
                text(im,"Defending the cutback",10,33,.92);text(im,"Medium match 9     /     Half speed",830,31,.56)
                for (camera,s,k,guided),x,title in zip(pair,(8,600),("Original replay","Read the pass after release")):
                    text(im,title,x,70,.69)
                    im[83:359,x:x+576]=camera
                    text(im,f"Inkling {s['score'][0]} - {s['score'][1]} CPU      Controlled #{s['active']}",x,391)
                    owner=s["possession"]
                    possession="Loose ball" if owner[0]==-1 else f"{'Inkling' if owner[0]==0 else 'CPU'} #{owner[1]} on ball"
                    action=KEY_TO_ACTION[k].replace("_"," ");extra="   /   marking cue" if guided else ""
                    text(im,f"{possession}   /   {action}{extra}",x,428,.54)
                sink.write(im.tobytes()*(24 if j==len(feeds["usual"])-1 else 4))
        if enc.returncode:raise RuntimeError("Cutback video encoding failed")
        movie.replace(OUT/"cutback-comparison.mp4")


if __name__=="__main__":main()
