"""Display the actual trajectories in the same attack with and without marking their #3."""
from functools import lru_cache
import json
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from branch_guard_receiver import CACHE, PLAYERS, SCENARIO, SPAN, groups, situation
from evaluate_inkling import simulator_slot
from football_loop import football,state
from match_store import load_match
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id

SEED,START=11113,423
W,H=1192,532
WHITE=(241,248,247)
AMBER=(50,208,252)
BLUE=(207,109,46)
RED=(95,77,220)


def trace():
    path=next(p for p in groups()["train"] if p.stem==f"match-{SEED}")
    g=load_match(path)
    rows,fs=g["decisions"],g["features"]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    record=next(r for r in json.loads((PLAYERS/"players-development"/f"seed-{SEED}.json").read_text())["records"]
                if r["tick"]==START)
    assert record["available"]==[3,10]
    pair=json.loads((PLAYERS/"two-runners/example.json").read_text())["example"][0]["outcomes"]
    assert pair["second"]["target"]==10 and not pair["second"]["changed"] and pair["second"]["ga"]==1
    assert pair["first"]["target"]==3 and pair["first"]["regained"] and not pair["first"]["ga"]
    name,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=2048)
    def choose(system,prompt):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),prompt)).fetchone()
        assert hit
        return json.loads(hit[0])["key"]
    traces=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=SEED,episode_number=SEED%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for r in rows[:START]:
                obs=env.step(ids[r["action"]])[0][0]
            snap=env.get_state()
            original=state(obs,12,fs)
            assert original==rows[START]["state"]
            for policy in ("usual","any"):
                env.set_state(snap)
                s=original
                hist=rows[START-100:START].copy()
                trajectory=[]
                marking=policy=="any"
                for j in range(SPAN):
                    hist.append(dict(state=s,frame=START+j))
                    cue=situation(s,3) if marking and j<10 and s["active"]==original["active"] else None
                    marking=cue is not None
                    if policy=="usual":
                        key=rows[START+j]["reply"]
                        assert s==rows[START+j]["state"]
                    elif cue:
                        key=cue["mark"]
                    else:
                        a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                        key=choose(a["content"],b["content"])
                    hist[-1].update(reply=key,action=keys[key])
                    trajectory.append((s,marking,keys[key]))
                    s=state(env.step(ids[keys[key]])[0][0],12,fs)
                result=record["outcomes"][policy]
                assert (s["score"][0]-original["score"][0],s["score"][1]-original["score"][1])==(result["gf"],result["ga"])
                traces.append(trajectory)
        finally:
            env.close()
            db.close()
    return traces


def label(frame,txt,x,y,size=.64,color=WHITE,stroke=1):
    cv2.putText(frame,txt,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,stroke,cv2.LINE_AA)


def board(img,left,item,target):
    s,marking,button=item
    def pt(x,y):
        return left+round((x+1)*270),126+round((y+.42)/.84*292)
    line=(144,177,151)
    cv2.rectangle(img,pt(-1,-.42),pt(1,.42),(53,97,58),-1)
    cv2.rectangle(img,pt(-1,-.42),pt(1,.42),line,1)
    cv2.line(img,pt(0,-.42),pt(0,.42),line,1)
    cv2.ellipse(img,pt(0,0),(45,75//2),0,0,360,line,1)
    for side in (-1,1):
        a,b=sorted((side,side*.70))
        cv2.rectangle(img,pt(a,-.24),pt(b,.24),line,1)
    for team,col in (("theirs",RED),("ours",BLUE)):
        for n,(pos,on) in enumerate(zip(s[team],s[team+"_active"])):
            if not on:
                continue
            x,y=pt(*pos)
            if team=="theirs" and n==target or team=="ours" and n==s["active"]:
                cv2.circle(img,(x,y),12,AMBER if team=="theirs" else WHITE,2,cv2.LINE_AA)
            cv2.circle(img,(x,y),8,col,-1,cv2.LINE_AA)
            label(img,str(n),x-(6 if n==10 else 3),y+4,.30,WHITE)
    bp=pt(*s["ball"][:2])
    cv2.circle(img,bp,4,(16,27,16),-1,cv2.LINE_AA)
    cv2.circle(img,bp,3,WHITE,-1,cv2.LINE_AA)
    side,n=s["possession"]
    status=f"Our #{n} on the ball" if side==0 else f"Their #{n} on the ball" if side==1 else "Ball in flight"
    label(img,status,left,451,.68)
    label(img,f"Score  {s['score'][0]} - {s['score'][1]}",left+365,451,.68)
    controller="Test move" if marking else "Inkling"
    label(img,f"@ is our #{s['active']}     {controller}: {button.replace('_',' ')}",left,483,.59)


if __name__=="__main__":
    traces=trace()
    duration=sum(marking for _,marking,_ in traces[1])/10
    print(f"Initial marking instruction lasted {duration:.1f} seconds of simulation.",flush=True)
    with TemporaryDirectory(dir=PLAYERS) as tmp:
        video=Path(tmp)/"choice.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r","20","-i","pipe:0",
             "-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(video)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
            for t in range(86):
                img=np.full((H,W,3),(33,36,28),np.uint8)
                label(img,"Choosing who to mark",29,44,1.10,WHITE,2)
                label(img,"Medium 11v11  |  Our goal is on the left",638,42,.67)
                for x,run,title,target in zip((32,618),traces,("Usual play (initial move toward #10)",f"Toward #3 for {duration:.1f} s, then Inkling"),(10,3)):
                    label(img,title,x,99,.76,AMBER,2)
                    board(img,x,run[t],target)
                label(img,"White ring = our controlled defender (@)     Gold ring = runner shown at the start",32,515,.56)
                label(img,f"{t/10:.1f} seconds",992,515,.55)
                pipe.write(img.tobytes()*(24 if t in (0,80,85) else 3))
        if enc.returncode:
            raise RuntimeError("Could not encode the marking replay")
        video.replace(PLAYERS/"marking-their-3.mp4")
