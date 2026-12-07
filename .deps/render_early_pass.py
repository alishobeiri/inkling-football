"""Replay an observed offside and a legal early pass from the identical game state."""
import json,sqlite3,subprocess
from pathlib import Path
import cv2
import numpy as np
from scan_early_onside import OUT,SOURCE
from compare_dribble_pursuit import CACHE
from football_loop import football,state
from match_store import load_match,save
from phase_controls import options,native_controls,keys_for
from early_onside import SYSTEM,messages
from player_context import messages_at
from passing_targets import held_key
from sampling_protocol import policy_id
from onside_passing import margin

P=SOURCE/"medium/usual/match-16053.json"
T=2831
def collect(mode):
    g=load_match(P);rows=g["decisions"];fs=g["features"]
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    opts=dict(env_name=json.loads((P.parent/"settings.json").read_text())["scenario"],representation="raw",
              other_config_options=dict(game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,action_set=name,
                                        render_resolution_x=960,render_resolution_y=540))
    core=football.create_environment(**opts);camera=None
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    cp=(P.parent/"sampler-checkpoint.txt").read_text().strip()
    frames=[];events=[]
    try:
        raw=core.reset()[0]
        for row in rows[:T]:raw=core.step(ids[row["action"]])[0][0]
        camera=football.create_environment(**opts,render=True);camera.reset();camera.set_state(core.get_state())
        camera.disable_render();camera.render("rgb_array");hist=rows[:T].copy()
        before=rows[T]["state"];aim=held_key(before);holding=False
        for j in range(T,T+102):
            z=state(raw,12,fs)
            if mode=="usual":assert z==rows[j]["state"]
            obs=camera.unwrapped.observation()[0]
            if state(obs,12,fs)!=z:
                camera.set_state(core.get_state());camera.disable_render();camera.render("rgb_array")
                obs=camera.unwrapped.observation()[0]
            assert state(obs,12,fs)==z
            frames.append(cv2.resize(cv2.cvtColor(obs["frame"],cv2.COLOR_RGB2BGR),(640,360),interpolation=cv2.INTER_AREA))
            if mode=="usual":k=rows[j]["reply"]
            else:
                hist.append(dict(frame=j,state=z));args=dict(g,decisions=hist)
                pair=messages_at(args,j)
                if j==T:pair=messages(dict(args,features=dict(fs,early_onside={"system":SYSTEM})),j)
                elif holding:
                    if j-T>15 or z["mode"]!="normal" or z["active"]!=before["active"] or z["possession"]!=before["possession"]:holding=False
                    else:pair=[dict(role="system",content=SYSTEM),dict(role="user",content=
                                f"The ground pass is queued. {aim}=keep it aimed along the run | 5=leave the current controls")]
                rec=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,pair[0]["content"]),pair[1]["content"])).fetchone()
                if not rec:raise ValueError(("unverified model action",j))
                k=json.loads(rec[0])["key"]
                if j==T:holding=k=="p"
                hist[-1].update(reply=k,action=keys[k])
            events.append(dict(t=j-T,k=k,score=z["score"],pos=z["possession"],mode=z["mode"],shirt9_margin_m=round(margin(z,9),2)))
            if z["score"]!=before["score"] or j-T>=100:break
            raw=core.step(ids[keys[k]])[0][0];camera.step(ids[keys[k]])
    finally:
        if camera:camera.close()
        core.close();db.close()
    return frames,events
def put(im,s,x,y,size=.65):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(242,244,242),1,cv2.LINE_AA)
def run():
    runs={k:collect(k) for k in ("usual","early")}
    left=runs["usual"][1];right=runs["early"][1]
    foul=next(e["t"] for e in left if e["mode"]=="free_kick")
    receive=next(e["t"] for e in right if e["pos"]==[0,9])
    score=next(e["t"] for e in right if e["score"][0]>right[0]["score"][0])
    assert left[0]["k"]=="r" and right[0]["k"]=="p" and all(e["mode"]!="free_kick" for e in right)
    save(OUT/"timing-example.json",dict(seed=16053,frame=T,foul=foul,receive=receive,score=score,runs={k:v[1] for k,v in runs.items()}))
    dest=OUT/"time-the-pass.mp4";tmp=OUT/"time-the-pass.partial.mp4";end=max(receive,foul)+12
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x478","-r","10","-i","pipe:0",
             "-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE) as proc,proc.stdin as sink:
        for j in range(end+1):
            im=np.full((478,1304,3),(34,31,27),dtype=np.uint8)
            put(im,"Medium 11v11   |   Same position, two decisions",12,32,.88)
            for x,key,title in ((8,"usual","Original play"),(656,"early","Early ground pass")):
                fr,ev=runs[key];idx=min(j,len(fr)-1);scoreline=ev[idx]["score"]
                put(im,f"{title}     {scoreline[0]} - {scoreline[1]}",x,63,.72);im[76:436,x:x+640]=fr[idx]
                if key=="usual":
                    caption="Sprint with the ball" if j<4 else "Offside: free kick to the opponent" if j>=foul else "Original attack"
                else:
                    caption="Pass while #9 is still onside" if j<receive else "Onside reception by #9" if j<receive+8 else "Play continues after the legal pass"
                put(im,caption,x,463)
            sink.write(im.tobytes()*(10 if j in (0,receive,foul,score) else 1))
    if proc.returncode:raise RuntimeError(proc.returncode)
    tmp.replace(dest);print(dest,{"foul":foul,"received":receive,"goal":score})
if __name__=="__main__":run()
