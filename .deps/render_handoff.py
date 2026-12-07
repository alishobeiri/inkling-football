"""Render the recorded possession and Inkling's revised decisions side by side."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from test_closest_presser import CLIP_SEED, FILMED, OUT, SCENARIO, configuration
from football_loop import football, state
from match_store import load_match
from phase_controls import keys_for, native_controls, options

BRANCHES=("recorded","anticipate")
END=1057
LIGHT=(241,242,237)
BLUE=(244,196,96)
GREEN=(149,230,155)


def label(a,text,point,size=.57,color=LIGHT,width=1):
    cv2.putText(a,text,point,cv2.FONT_HERSHEY_SIMPLEX,size,color,width,cv2.LINE_AA)


def cameras(traces,branches):
    cfg=configuration()
    name,idx,_=native_controls(*options(cfg))
    codes={k:idx[a] for k,a in keys_for(*options(cfg)).items()}
    setup=dict(env_name=SCENARIO,representation="raw",other_config_options=dict(
        game_engine_random_seed=CLIP_SEED,episode_number=CLIP_SEED%2,action_set=name,
        render_resolution_x=960,render_resolution_y=540))
    env=football.create_environment(**setup);camera=None
    out={}
    try:
        g=load_match(FILMED/f"match-{CLIP_SEED}.json")
        start=traces["recorded"][0]["tick"]
        env.reset()
        for row in g["decisions"][:start]:
            env.step(idx[row["action"]])
        initial=env.get_state()
        camera=football.create_environment(**setup,render=True)
        camera.reset()
        for branch in branches:
            env.set_state(initial);camera.set_state(initial);camera.disable_render();camera.render("rgb_array")
            frames=[]
            for item in traces[branch]:
                if item["tick"]>END:break
                raw=env.unwrapped.observation()[0];tv=camera.unwrapped.observation()[0]
                if state(raw,12,cfg)!=state(tv,12,cfg):
                    camera.set_state(env.get_state());camera.disable_render();camera.render("rgb_array")
                    tv=camera.unwrapped.observation()[0]
                assert state(raw,12,cfg)==state(tv,12,cfg) and int(raw["active"])==item["active"]
                np.testing.assert_allclose(np.asarray(item["pos"]),raw["left_team"]*[54.4,83.6],atol=.00002)
                # Crop the game's spectator scoreboard; both game states are verified as 2-0.
                tv=cv2.cvtColor(tv["frame"][48:,:,:],cv2.COLOR_RGB2BGR)
                frames.append(cv2.resize(tv,(586,300),interpolation=cv2.INTER_AREA))
                env.step(codes[item["key"]]);camera.step(codes[item["key"]])
            out[branch]=frames
    finally:
        if camera is not None:camera.close()
        env.close()
    return out


def panel(trace,j):
    a=np.full((200,586,3),(54,79,51),np.uint8)
    def pt(pos):
        return round(285+14*(pos[0]+22)),round(102+9*(pos[1]-1))
    for x in range(-45,1,5):
        col=pt((x,0))[0];cv2.line(a,(col,0),(col,200),(65,91,62),1)
    for y in range(-15,21,5):
        row=pt((0,y))[1];cv2.line(a,(0,row),(586,row),(65,91,62),1)
    item=trace[j]
    for i,p in enumerate(item["pos"]):
        if i not in (6,7):cv2.circle(a,pt(p),4,(163,166,113),-1,cv2.LINE_AA)
    for p in item["opp"]:
        cv2.circle(a,pt(p),4,(124,144,201),-1,cv2.LINE_AA)
    for shirt,color in ((6,BLUE),(7,GREEN)):
        line=np.array([pt(r["pos"][shirt]) for r in trace[:j+1]],dtype=np.int32)
        if len(line)>1:cv2.polylines(a,[line],False,color,2,cv2.LINE_AA)
        x,y=pt(item["pos"][shirt])
        cv2.circle(a,(x,y),6,color,-1,cv2.LINE_AA)
        dx,dy=(-28,20) if shirt==6 else (7,-9)
        label(a,f"#{shirt}",(x+dx,y+dy),.51,(25,37,27),3)
        label(a,f"#{shirt}",(x+dx,y+dy),.51,color)
    cv2.circle(a,pt(item["pos"][item["active"]]),11,LIGHT,2,cv2.LINE_AA)
    cv2.circle(a,pt(item["ball"]),3,(255,255,255),-1,cv2.LINE_AA)
    return a


def render(variant="handoff"):
    source="replay-traces.json" if variant=="handoff" else f"{variant}-replay-traces.json"
    traces=json.loads((OUT/source).read_text())
    danger=variant=="danger-only"
    new_branch="first_closest" if danger else "anticipate"
    tv=cameras(traces,("recorded",new_branch))
    names={"handoff":"earlier-handoff.mp4","first-touch":"earlier-handoff-directional.mp4",
           "danger-only":"keep-shape-outside-danger.mp4"}
    dest=OUT/names[variant]
    with tempfile.TemporaryDirectory(dir=OUT) as scratch:
        video=Path(scratch)/"comparison.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1200x670","-r","25",
             "-i","pipe:0","-an","-c:v","libx264","-preset","veryfast","-crf","19","-threads","2",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(video)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            with enc.stdin as pipe:
                for j in range(len(tv["recorded"])):
                    im=np.full((670,1200,3),(29,34,32),np.uint8)
                    title="Protecting the flank outside shooting range" if danger else "When should #6 hand off the carrier?"
                    label(im,title,(12,36),.96,LIGHT,2)
                    label(im,"Medium 11v11  /  2-0  /  Quarter speed",(798,34),.58)
                    right={"danger-only":"Keep shape outside danger","first-touch":"Earlier handoff with a directional press",
                           "handoff":"Earlier handoff"}[variant]
                    for x,b,title in ((10,"recorded","Original match"),(604,new_branch,right)):
                        tr=traces[b];r=tr[j]
                        label(im,title,(x,74),.76,LIGHT,2)
                        im[88:388,x:x+586]=tv[b][j]
                        im[396:596,x:x+586]=panel(tr,j)
                        event={"w":"switch","c":"press carrier","5":"keep held controls","8":"move up",
                               "4":"move left","2":"move down","6":"move right","3":"move down-right","1":"move down-left"}
                        label(im,f"@ #{r['active']}     {event.get(r['key'],r['key'])}",(x+6,624),.68)
                    label(im,"White ring = controlled player",(14,656),.57)
                    label(im,"#6 right-back",(470,656),.58,BLUE,2);label(im,"#7 midfielder",(675,656),.58,GREEN,2)
                    label(im,f"{(traces['recorded'][j]['tick']-1042)/10:+.1f} s from #7 nearest",(924,656),.53)
                    for _ in range(10):pipe.write(im.tobytes())
        if enc.returncode:raise RuntimeError("Video encoding failed")
        video.replace(dest)
    print(dest,flush=True)


if __name__=="__main__":render(sys.argv[1].removeprefix("--") if len(sys.argv)>1 else "handoff")
