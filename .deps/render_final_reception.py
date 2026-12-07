"""Show the same hard scoring attack with and without the sampled early switch."""
import json
import sqlite3
import subprocess
import cv2
import numpy as np
from audit_final_receptions import OUT
from compare_dribble_pursuit import CACHE
from football_loop import football,state
from match_store import load_match,save
from pass_defender_assignment import SWITCH_SYSTEM
from pass_review import decide
from phase_controls import native_controls,options,keys_for
from sampling_protocol import policy_id

def track(path,event,mode):
    g=load_match(path);fs=g["features"];rows=g["decisions"];start=event["tick"];n=g["seed"]
    keys=keys_for(*options(fs));name,ids,_=native_controls(*options(fs));cfg=dict(fs,pass_defender_assignment=dict(
        mode="switch_only",system=SWITCH_SYSTEM,forecast=json.loads((OUT/"forecast.json").read_text())))
    settings=dict(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
        other_config_options=dict(action_set=name,game_engine_random_seed=n,episode_number=n%2,render_resolution_x=960,render_resolution_y=540))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    core=football.create_environment(**settings);cam=None;db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    frames=[];trace=[]
    def answer(pair):
        system,question=pair[0]["content"],pair[-1]["content"]
        r=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),question)).fetchone()
        if r is None:raise ValueError("Missing hosted action at this observation")
        return json.loads(r[0])["key"]
    try:
        raw=core.reset()[0]
        for row in rows[:start-8]:raw=core.step(ids[row["action"]])[0][0]
        cam=football.create_environment(**settings,render=True);cam.reset();cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
        hist=rows[:start].copy();new=event["outcomes"]["switch_only"];until=event["outcomes"]["usual"]["ga"]
        for i in range(start-8,start+new["regain"]+3):
            s=state(raw,12,fs);age=i-start
            if mode=="usual" or age<=0:assert s==rows[i]["state"]
            f=cam.unwrapped.observation()[0]
            if state(f,12,fs)!=s:
                cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array");f=cam.unwrapped.observation()[0]
            assert state(f,12,fs)==s
            frames.append(cv2.resize(cv2.cvtColor(f["frame"],cv2.COLOR_RGB2BGR),(640,360),interpolation=cv2.INTER_AREA))
            trace.append(dict(age=age,shirt=s["active"],score=s["score"],owner=s["possession"]))
            if mode=="usual" and s["score"][1]>rows[start]["state"]["score"][1]:break
            if age==new["regain"] and mode!="usual":
                assert all(z["owner"][0]==0 for z in trace[-3:]);break
            if mode=="usual" or age<0:k=rows[i]["reply"]
            else:
                hist.append(dict(frame=i,state=s))
                # This arm offers a switch exactly once at the release, then returns to the full usual policy.
                k=decide(dict(g,features=cfg if age==0 else fs,decisions=hist),i,answer)
                hist[-1].update(reply=k,action=keys[k])
                if age==0:assert k=="w"
                if age==1:assert s["active"]==new["shirt_after"]
            act=ids[keys[k]];raw=core.step(act)[0][0];cam.step(act)
    finally:
        if cam:cam.close()
        core.close();db.close()
    return frames,trace
def write():
    n=16244
    event=next(r for r in json.loads((OUT/f"goals-hard/seed-{n}.json").read_text())["records"] if r["tick"]==2599)
    saved=next(e for e in json.loads((OUT/"scoring-pass-coverage.json").read_text())["events"] if e["seed"]==n and e["tick"]==2599)
    from pathlib import Path
    runs=[track(Path(saved["file"]),event,k) for k in ("usual","switch")]
    a,b=runs[0][1],runs[1][1]
    assert a[0]==b[0] and a[-1]["score"][1]==b[-1]["score"][1]+1 and b[-1]["owner"][0]==0
    save(OUT/"video-verification.json",dict(seed=n,tick=2599,original=a,early_switch=b))
    dest=OUT/"defending-the-incoming-pass.mp4";temp=dest.with_suffix(".partial.mp4")
    def label(im,s,x,y,size):cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(240,244,245),1,cv2.LINE_AA)
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x478","-r","10","-i","pipe:0",
        "-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)],stdin=subprocess.PIPE) as proc,proc.stdin as sink:
        for i in range(max(len(a),len(b))):
            im=np.full((478,1304,3),(31,32,29),np.uint8)
            label(im,"Switching while the pass travels",12,32,.90);label(im,"Hard 11v11",1150,31,.64)
            for col,((frames,events),title) in enumerate(zip(runs,("Current player","Early switch"))):
                x=8+648*col;j=min(i,len(frames)-1);z=events[j];age=z["age"];sc=z["score"]
                label(im,f"{title}     {sc[0]} - {sc[1]}",x,64,.76);im[76:436,x:x+640]=frames[j]
                caption=f"Controlling #{z['shirt']}"
                if col==1 and age==0:caption="Inkling requests a switch"
                if col==1 and 1<=age<=5:caption=f"Control moves to #{z['shirt']}"
                if col==0 and j==len(frames)-1:caption="Opponent scores"
                if col==1 and j==len(frames)-1:caption=f"Inkling's team regains possession"
                label(im,caption,x,462,.68)
            sink.write(im.tobytes()*(9 if i in (8,9,len(a)-1,len(b)-1) else 1))
    if proc.returncode:raise RuntimeError("Video encode failed")
    temp.replace(dest);print(dest,flush=True)
if __name__=="__main__":write()
