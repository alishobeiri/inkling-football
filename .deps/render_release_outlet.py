"""Render both verified paths for the same offside-prone short pass in a real hard fixture."""
from pathlib import Path
import json,sqlite3,subprocess
import cv2
import numpy as np
from check_kick_release_aim import OUT
from compare_dribble_pursuit import CACHE
from football_loop import football,state
from kick_release_aim import SYSTEM,decide as review
from match_store import load_match,save
from pass_review import decide as usual
from phase_controls import keys_for,native_controls,options
from sampling_protocol import policy_id

def track(e,mode):
    path=Path(e["path"]);g=load_match(path);fs=g["features"];rows=g["decisions"];i=e["tick"]
    cfg=dict(fs,kick_release_aim=dict(rule=e["rule"],system=SYSTEM));controls=keys_for(*options(fs));name,ids,_=native_controls(*options(fs))
    args=dict(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",other_config_options=dict(
        action_set=name,game_engine_random_seed=e["seed"],episode_number=e["seed"]%2,render_resolution_x=960,render_resolution_y=540))
    checkpoint=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    def choose(pair):
        a,b=pair;record=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,a["content"]),b["content"])).fetchone()
        assert record is not None
        return json.loads(record[0])["key"]
    core=football.create_environment(**args);cam=None;frames=[];trace=[];hist=rows[:i].copy()
    try:
        raw=core.reset()[0]
        for row in rows[:i-10]:raw=core.step(ids[row["action"]])[0][0]
        cam=football.create_environment(**args,render=True);cam.reset();cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
        for j in range(i-10,i+50):
            s=state(raw,12,fs)
            if mode=="original" or j<=i:assert s==rows[j]["state"]
            view=cam.unwrapped.observation()[0]
            if state(view,12,fs)!=s:
                cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array");view=cam.unwrapped.observation()[0]
            assert state(view,12,fs)==s
            frames.append(cv2.resize(cv2.cvtColor(view["frame"],cv2.COLOR_RGB2BGR),(640,360),interpolation=cv2.INTER_AREA))
            if mode=="original" or j<i:k=rows[j]["reply"]
            else:
                hist.append(dict(frame=j,state=s))
                k=(review if j==i else usual)(dict(g,decisions=hist,features=cfg if j==i else fs),j,choose)
                hist[-1].update(reply=k,action=controls[k])
            trace.append(dict(age=j-i,key=k,active=s["active"],possession=s["possession"],mode=s["mode"],score=s["score"]))
            if j==i:assert k==(e["proposed"] if mode=="original" else e["other"])
            action=ids[controls[k]];raw=core.step(action)[0][0];cam.step(action)
    finally:
        if cam:cam.close()
        db.close();core.close()
    return frames,trace

def run():
    r=next(r for r in json.loads((OUT/"release-test-hard/seed-16248.json").read_text())["records"] if r["event"]["tick"]==2545)
    assert r["outcomes"]["usual"]["first"]=="offside" and r["outcomes"]["aim"]["first"]=="onside teammate"
    e=r["event"];runs=[track(e,m) for m in ("original","alternative")]
    old,new=[q[1] for q in runs]
    flag=next(z["age"] for z in old if z["age"]>0 and z["mode"]=="free_kick")
    arrival=next(z["age"] for z in new if z["age"]>0 and z["possession"]==[0,e["mate"]])
    referee=json.loads((Path(e["path"]).parents[2]/"referee"/"hard-guard-match-16248.json").read_text())
    assert any(q["awarded_to"]==1 and q["decision"]==e["tick"]+flag-1 for q in referee["offsides"])
    save(OUT/"release-video-verification.json",dict(seed=e["seed"],tick=e["tick"],whistle_after=flag,completion_after=arrival,original=old,alternative=new))
    path=OUT/"onside-support-pass.mp4";temp=path.with_suffix(".partial.mp4")
    def text(im,t,x,y,size):cv2.putText(im,t,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(240,244,245),1,cv2.LINE_AA)
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x488","-r","10","-i","pipe:0","-an",
                "-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)],stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for j in range(10+max(flag,arrival)+5):
            im=np.full((488,1304,3),(34,35,31),np.uint8);age=j-10
            text(im,"The same short pass, two choices of receiver",10,34,.9);text(im,"Hard 11v11",1150,33,.63)
            for col,(frames,tr) in enumerate(runs):
                x=8+648*col
                title="Original pass" if col==0 else "Inkling rechecks the aim"
                text(im,title,x,67,.73)
                stop=flag if col==0 else arrival+3;at=min(j,stop+10);im[78:438,x:x+640]=frames[at]
                if age<0:caption="Preparing the short pass"
                elif col==0:caption="Inkling aims upfield" if age<flag else "Offside. Opponent free kick."
                else:caption=f"Inkling aims at onside #{e['mate']}" if age<arrival else f"#{e['mate']} receives the pass in open play"
                text(im,caption,x,470,.68)
            repeats=9 if age in (0,flag,arrival) else 2
            sink.write(im.tobytes()*repeats)
    if enc.returncode:raise RuntimeError("ffmpeg could not encode the replay")
    temp.replace(path);print(path,flush=True)
if __name__=="__main__":run()
