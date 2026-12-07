"""Render a verified TV replay with a fixed-coordinate close-up of three defenders through a switch."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from audit_switch_motion import METRES,OUT,ROOT,SOURCE
from evaluate_inkling import SCENARIO
from football_loop import football,state
from match_store import load_match,save
from phase_controls import native_controls,options

SEED=7366
FIRST=1047
START=FIRST-10
END=FIRST+20
SHIRTS=(6,3,7)
COLORS={6:(255,189,89),3:(123,211,247),7:(155,232,141)}
INK=(239,243,242)
MUTED=(179,195,191)


def label(im,text,where,size=.58,color=INK,weight=1):
    cv2.putText(im,text,where,cv2.FONT_HERSHEY_SIMPLEX,size,color,weight,cv2.LINE_AA)


def capture(game):
    rows=game["decisions"];cfg=game["features"];name,indices,_=native_controls(*options(cfg))
    create=dict(env_name=SCENARIO,representation="raw",other_config_options=dict(
        game_engine_random_seed=SEED,episode_number=SEED%2,action_set=name,
        render_resolution_x=960,render_resolution_y=540))
    env=football.create_environment(**create);camera=None;frames=[]
    try:
        obs=env.reset()[0]
        for t in range(END+1):
            if t==START:
                camera=football.create_environment(**create,render=True)
                camera.reset();camera.set_state(env.get_state())
                camera.disable_render();camera.render("rgb_array")
                view=camera.unwrapped.observation()[0]
            if t>=START:
                expected=rows[t]["state"]
                assert state(obs,12,cfg)==expected
                if state(view,12,cfg)!=expected:
                    camera.set_state(env.get_state());camera.disable_render();camera.render("rgb_array")
                    view=camera.unwrapped.observation()[0]
                assert state(view,12,cfg)==expected
                frames.append(dict(tick=t,active=int(obs["active"]),score=list(map(int,obs["score"])),button=rows[t-1]["reply"],
                    camera=cv2.cvtColor(view["frame"],cv2.COLOR_RGB2BGR),ours=obs["left_team"].copy()*METRES,
                    theirs=obs["right_team"].copy()*METRES,our_on=obs["left_team_active"].copy(),
                    their_on=obs["right_team_active"].copy(),ball=obs["ball"][:2].copy()*METRES))
            if t==END:
                break
            button=indices[rows[t]["action"]]
            obs=env.step(button)[0][0]
            if camera is not None:view=camera.step(button)[0][0]
    finally:
        if camera is not None:camera.close()
        env.close()
    return frames


def render(frames):
    coords=np.vstack([np.vstack([f["ours"][list(SHIRTS)],f["ball"]]) for f in frames])
    centre=(coords.max(0)+coords.min(0))/2
    scale=min(464/(np.ptp(coords[:,0])+6),394/(np.ptp(coords[:,1])+5))
    def pt(a):
        x,y=(a-centre)*scale
        return int(252+x),int(211+y)
    def inside(point):
        return 7<point[0]<497 and 7<point[1]<415
    dist=np.zeros(3)
    for j,f in enumerate(frames):
        im=np.full((600,1312,3),(27,32,31),np.uint8)
        label(im,"Three switches to reach midfielder #7",(20,37),.88,INK,2)
        label(im,"Medium 11v11   /   Quarter speed",(920,35),.66)
        im[65:506,18:802]=cv2.resize(f["camera"],(784,441),interpolation=cv2.INTER_AREA)
        # The spectator is attached mid-match. Draw the score from the verified match state.
        cv2.rectangle(im,(132,70),(411,97),(38,45,39),-1)
        label(im,f"Inkling   {f['score'][0]} - {f['score'][1]}   Medium CPU",(145,90),.56,INK,1)
        pitch=np.full((424,504,3),(60,88,46),np.uint8)
        for x in range(-55,56,5):
            px=pt(np.array([x,0]))[0]
            cv2.line(pitch,(px,0),(px,424),(74,102,61),1)
        for y in range(-35,36,5):
            py=pt(np.array([0,y]))[1]
            cv2.line(pitch,(0,py),(504,py),(74,102,61),1)
        for team,key,color in (("theirs","their_on",(116,132,179)),("ours","our_on",(167,155,122))):
            for n,pos in enumerate(f[team]):
                if f[key][n] and (team!="ours" or n not in SHIRTS) and inside(pt(pos)):
                    cv2.circle(pitch,pt(pos),4,color,-1,cv2.LINE_AA)
        for n in SHIRTS:
            path=np.array([pt(prev["ours"][n]) for prev in frames[max(0,j-10):j+1]],np.int32)
            if len(path)>1:cv2.polylines(pitch,[path],False,COLORS[n],3,cv2.LINE_AA)
            x,y=pt(f["ours"][n])
            cv2.circle(pitch,(x,y),6,COLORS[n],-1,cv2.LINE_AA)
            if f["active"]==n:cv2.circle(pitch,(x,y),12,(255,255,255),2,cv2.LINE_AA)
            dx,dy={3:(-27,-8),6:(6,21),7:(10,-10)}[n]
            label(pitch,f"#{n}",(x+dx,y+dy),.51,(26,37,23),3)
            label(pitch,f"#{n}",(x+dx,y+dy),.51,COLORS[n],1)
        cv2.circle(pitch,pt(f["ball"]),4,(250,250,250),-1,cv2.LINE_AA)
        im[86:510,808:1312]=pitch
        label(im,"Same shirts throughout  /  trails show 1 second",(821,77),.54,MUTED)
        if FIRST<f["tick"]<=FIRST+3:
            dist+=np.linalg.norm(f["ours"][list(SHIRTS)]-frames[j-1]["ours"][list(SHIRTS)],axis=1)
        prefix="Before switching" if f["tick"]<=FIRST else f"Switch {f['tick']-FIRST} of 3" if f["tick"]<=FIRST+3 else "After switching"
        label(im,f"{prefix}     @ controls #{f['active']}",(20,544),.77,INK,2)
        label(im,"Distance during the three presses",(20,578),.60,MUTED)
        for k,n in enumerate(SHIRTS):
            label(im,f"#{n}   {dist[k]:.2f} m",(385+200*k,578),.66,COLORS[n],2)
        yield im


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    game=load_match(SOURCE/f"match-{SEED}.json");frames=capture(game)
    sw=[f for f in frames if FIRST<=f["tick"]<=FIRST+3]
    assert [f["active"] for f in sw]==[6,3,6,7] and all(f["button"]=="w" for f in sw[1:])
    dest=OUT/"three-switches-to-midfield.mp4"
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        file=Path(temp)/"switches.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1312x600","-r","25",
             "-i","pipe:0","-an","-c:v","libx264","-preset","veryfast","-crf","18","-threads","2",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(file)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as pipe:
                for frame in render(frames):
                    raw=frame.tobytes()
                    for _ in range(10):pipe.write(raw)
        if encoder.returncode:raise RuntimeError("Switch video encoding failed")
        file.replace(dest)
    distances=np.linalg.norm(np.diff(np.stack([f["ours"] for f in sw]),axis=0),axis=2).sum(0)
    save(OUT/"clip.json",dict(seed=SEED,first_switch_frame=FIRST,seconds_for_three_switches=.3,score=game["score"],
         shirt_sequence=[f["active"] for f in sw],distances_m={n:float(distances[n]) for n in SHIRTS},
         rendered_frames=len(frames),native_positions_verified=True,playback_speed=.25))
    print(dest,distances[list(SHIRTS)],flush=True)
