"""Render the first verified interception that becomes delivery to Inkling's named teammate."""
import json
import subprocess

import cv2
import numpy as np

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from football_loop import football, state
from match_store import load_match,save
from phase_controls import native_controls,options
from test_two_touch_receivers import OUT,QUAL


def caption(frame,words,x,y,size=.49,color=(225,232,237)):
    cv2.putText(frame,words,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def main():
    baseline=json.loads((OUT/"heading-probe.json").read_text())["arms"]["recorded"]
    latest=json.loads((OUT/"remembered-contacts.json").read_text())["records"]
    updated={(r["seed"],r["tick"]):r for r in latest}
    a,b=next((r,updated[r["seed"],r["tick"]]) for r in sorted(baseline,key=lambda x:(x["seed"],x["tick"]))
             if r["contact"]==4 and r["first_owner"] and r["first_owner"][0]==1 and
             updated[r["seed"],r["tick"]]["contact"]==4 and updated[r["seed"],r["tick"]]["first_owner"]==[0,r["target"]])
    seed,t=a["seed"],a["tick"]
    path=QUAL/("first" if seed<18965 else "second")/"usual"/f"match-{seed}.json"
    g=load_match(path);rows=g["decisions"];fs=g["features"]
    arms=[]
    for folder,key in (("forks","two_touch"),("remembered","remembered")):
        records=json.loads((OUT/folder/f"seed-{seed}.json").read_text())["records"]
        arms.append(next(r["arms"][key]["buttons"] for r in records if r["tick"]==t))
    start=t-15;end=t+min(43,len(arms[0]),len(arms[1]))
    assert end>t+max(a["stop"],b["stop"])
    tracks=[]
    with simulator_slot():
        core,keys,ids=setup(g,path)
        actions,_,_=native_controls(*options(fs))
        cam=football.create_environment(env_name="11_vs_11_hard_stochastic",representation="raw",render=True,
            other_config_options=dict(game_engine_random_seed=seed,episode_number=seed%2,action_set=actions,
                                      render_resolution_x=960,render_resolution_y=540))
        try:
            raw=core.reset()[0];cam.reset()
            for row in rows[:start]:raw=core.step(ids[row["action"]])[0][0]
            snap=core.get_state();saved=raw
            for buttons,e in zip(arms,(a,b)):
                raw=saved;core.set_state(snap)
                cam.set_state(snap);cam.disable_render();cam.render("rgb_array")
                frames=[]
                for i in range(start,end+1):
                    expected=state(raw,g["view"],fs)
                    if i<=t:assert expected==rows[i]["state"]
                    if i==t+e["stop"]:assert expected["possession"]==e["first_owner"]
                    view=cam.unwrapped.observation()[0]
                    if state(view,g["view"],fs)!=expected:
                        cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
                        view=cam.unwrapped.observation()[0];assert state(view,g["view"],fs)==expected
                    frame=cv2.resize(cv2.cvtColor(view["frame"],cv2.COLOR_RGB2BGR),(640,360))
                    frames.append(frame)
                    if i<end:
                        button=rows[i]["reply"] if i<t else buttons[i-t]
                        raw=core.step(ids[keys[button]])[0][0];cam.step(ids[keys[button]])
                tracks.append(frames)
        finally:
            cam.close();core.close()
    dest=OUT/"remembered-receiver.mp4";tmp=OUT/"remembered-receiver.partial.mp4"
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1280x480","-r","10",
         "-i","pipe:0","-an","-c:v","libx264","-crf","18","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    count=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc,proc.stdin as stream:
        for i in range(start,end+1):
            f=np.full((480,1280,3),(35,31,25),dtype=np.uint8)
            caption(f,f"Our #{a['passer']} turns to pass to our #{a['target']}",18,26,.75,(240,245,247))
            for k,(frames,e,title) in enumerate(zip(tracks,(a,b),("Without pass memory","With pass memory"))):
                x=640*k;caption(f,title,x+18,53,.61)
                f[65:425,x:x+640]=frames[i-start]
                if i>=t+e["stop"]:
                    side,shirt=e["first_owner"]
                    text=(f"Our #{shirt} receives the intended pass" if side==0 else f"Their #{shirt} intercepts")
                elif i==t:text=f"Our #{e['passer']} aims toward our #{e['target']}"
                elif i==t+1:text="Inkling presses short pass"
                elif i>t+1:text="Ground pass in progress"
                else:text="Same starting position"
                caption(f,text,x+18,456,.65,(155,229,189) if k else (214,221,230))
            repetitions=8 if i in (t+1,end) else 2
            stream.write(f.tobytes()*repetitions);count+=repetitions
    assert proc.returncode==0
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=codec_name,width,height,nb_frames,duration","-of","json",str(tmp)]))["streams"][0]
    assert (info["codec_name"],int(info["nb_frames"]))==("h264",count)
    tmp.replace(dest)
    save(OUT/"replay-example.json",dict(seed=seed,tick=t,passer=a["passer"],receiver=a["target"],video=info,
         selection="First verified pair by seed and tick where the original ground pass was intercepted and the new ground pass reached the named teammate."))
    print(seed,t,info,flush=True)


if __name__=="__main__":main()
