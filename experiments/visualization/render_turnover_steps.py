"""Show an actual held attacking direction and an early defensive turn from the same native state."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_turnover_steps import OUT,metres,bearing_velocity
from branch_turnover_steps import DEST,SOURCE
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football
from match_store import load_match
from phase_controls import native_controls,options,keys_for
from player_context import KEY_TO_ACTION

SEED,TICK=169328836,1720
SHIRT=10
LIGHT=(239,244,239); DIM=(192,202,196); GOLD=(100,210,248); BLUE=(255,195,102)


def label(im,text,x,y,size=.55,color=LIGHT,width=1):
    cv2.putText(im,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,width,cv2.LINE_AA)


def collect(g,c,method):
    rows=g["decisions"];fs=g["features"]
    names,indices,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    setup=dict(env_name=SCENARIO,representation="raw",other_config_options=dict(game_engine_random_seed=SEED,
               episode_number=SEED%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
    core=football.create_environment(**setup);cam=None;frames=[]
    try:
        obs=core.reset()[0]
        for r in rows[:TICK-5]:obs=core.step(indices[r["action"]])[0][0]
        cam=football.create_environment(**setup,render=True)
        cam.reset();cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
        for j,f in enumerate(c["prior"]+c[method][:7]):
            view=cam.unwrapped.observation()[0]
            if not (np.allclose(view["left_team"],obs["left_team"]) and np.allclose(view["ball"],obs["ball"])):
                cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array");view=cam.unwrapped.observation()[0]
            assert np.allclose(view["left_team"],obs["left_team"]) and np.allclose(view["ball"],obs["ball"])
            assert int(obs["active"])==f["on"]
            assert np.allclose(metres(np.round(obs["left_team"][SHIRT].astype(float),3)),f["shirt"])
            assert np.allclose(metres(np.round(obs["ball"].astype(float),3)),f["ball"])
            frames.append(cv2.resize(cv2.cvtColor(view["frame"][65:,:,:],cv2.COLOR_RGB2BGR),(600,285),interpolation=cv2.INTER_AREA))
            if j<11:
                button=indices[keys[f["button"]]]
                obs=core.step(button)[0][0];cam.step(button)
    finally:
        if cam:cam.close()
        core.close()
    return frames


def panel(im,x,j,track,shot,name):
    f=track[j];offset=j-5
    label(im,name,x,80,.7,LIGHT,2)
    im[96:381,x:x+600]=shot
    patch=np.full((170,600,3),(52,82,53),np.uint8)
    start=track[5]["shirt"]
    # Both panels share the same view of the touchline, with our goal to the left.
    def pt(p):return int(324+(p[0]-start[0])*23),int(86+(p[1]-start[1])*23)
    for a in range(-55,56,5):
        u,_=pt((a,0));cv2.line(patch,(u,0),(u,170),(61,93,61),1)
    _,y=pt((0,-35));cv2.line(patch,(0,y),(600,y),(178,189,179),2)
    for team,color in (("ours",BLUE),("theirs",(147,141,234))):
        for n,p in enumerate(f[team]):
            if team=="ours" and n==SHIRT:continue
            cv2.circle(patch,pt(p),5,color,-1,cv2.LINE_AA)
    for a,b in zip(track[:j],track[1:j+1]):
        cv2.line(patch,pt(a["shirt"]),pt(b["shirt"]),BLUE,3,cv2.LINE_AA)
        cv2.line(patch,pt(a["ball"]),pt(b["ball"]),LIGHT,1,cv2.LINE_AA)
    cv2.circle(patch,pt(f["ball"]),5,LIGHT,-1,cv2.LINE_AA)
    cv2.circle(patch,pt(f["shirt"]),8,BLUE,2,cv2.LINE_AA)
    px,py=pt(f["shirt"]);label(patch,"#10",px+14,py+4,.49,BLUE,1)
    im[394:564,x:x+600]=patch
    action=KEY_TO_ACTION[f["button"]].replace("_"," ")
    if action=="idle":action="idle (right stays held)"
    label(im,f"Controlled #{f['on']}   |   "+action,x+3,596,.63,GOLD,1)
    if offset>=0:
        displacement=np.asarray(f["shirt"])-start
        radial=bearing_velocity(start,track[5]["ball"],displacement)
        s="toward" if radial>=0 else "away from"
        label(im,f"#10 moved {abs(radial):.2f} m {s} the initial ball position",x+3,630,.54)
    else:label(im,"Before the interception",x+3,630,.54,DIM)


def main():
    g=load_match(SOURCE/f"match-{SEED}.json")
    c=next(c for c in json.loads((DEST/f"seed-{SEED}.json").read_text())["cases"] if c["tick"]==TICK)
    tracks=[c["prior"]+c[m][:7] for m in ("original","changed")]
    with simulator_slot(interactive=True):shots=[collect(g,c,m) for m in ("original","changed")]
    with tempfile.TemporaryDirectory(dir=OUT) as d:
        dest=Path(d)/"replay.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x664","-r","20","-i","pipe:0","-an",
             "-c:v","libx264","-threads","2","-crf","18","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as sink:
            for j in range(12):
                im=np.full((664,1240,3),(26,32,28),np.uint8)
                label(im,"The first step after an interception",14,39,.94,LIGHT,2)
                text="Their first touch" if j==5 else f"{abs(j-5)/10:.1f} s "+("after" if j>5 else "before")+" their touch"
                label(im,text,890,38,.65,GOLD)
                for col,title in enumerate(("Recorded match","Same turnover, earlier turn")):
                    panel(im,14+col*612,j,tracks[col],shots[col][j],title)
                sink.write(im.tobytes()*(30 if j in (5,11) else 8))
        if enc.returncode:raise RuntimeError("Could not encode turnover comparison")
        dest.replace(OUT/"first-step-comparison.mp4")


if __name__=="__main__":
    main()
