"""Render the first medium replay where preserving the original aim reaches a teammate."""
import json,subprocess
import numpy as np
import cv2
from probe_contested_outlet import BASE
from compare_onside_aim import OUT
from football_loop import football,state
from match_store import load_match
from phase_controls import options,native_controls,keys_for
from passing_targets import held_key

def frames(path,event,mode):
    g=load_match(path);rows=g["decisions"];fs=g["features"];i=event["tick"]
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    opts=dict(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
              other_config_options=dict(action_set=name,game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,
                                        render_resolution_x=960,render_resolution_y=540))
    branch=event["outcomes"][mode];core=football.create_environment(**opts);cam=None;images=[]
    try:
        raw=core.reset()[0]
        for r in rows[:i-7]:raw=core.step(ids[r["action"]])[0][0]
        cam=football.create_environment(**opts,render=True);cam.reset();cam.set_state(core.get_state())
        cam.disable_render();cam.render("rgb_array")
        for t in range(-7,branch["steps"]+1):
            s=state(raw,12,fs)
            if t<=0 or mode=="usual":assert s==rows[i+t]["state"]
            obs=cam.unwrapped.observation()[0]
            if state(obs,12,fs)!=s:
                cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
                obs=cam.unwrapped.observation()[0]
            assert state(obs,12,fs)==s
            frame=cv2.resize(cv2.cvtColor(obs["frame"],cv2.COLOR_RGB2BGR),(640,360),interpolation=cv2.INTER_AREA)
            if t<0:caption=f'#{s["active"]} prepares the pass'
            elif t<branch["steps"]:caption="Turn upfield during the pass" if mode=="usual" else "Keep the original passing angle"
            elif mode=="usual":
                assert s["mode"]=="free_kick"
                caption="Offside. Free kick to the opponent."
            else:
                side,shirt=s["possession"];assert side==0 and shirt!=rows[i]["state"]["active"] and s["mode"]=="normal"
                caption=f"#{shirt} receives in open play."
            images.append((frame,caption))
            if t==branch["steps"]:break
            k=rows[i+t]["reply"] if t<0 else branch["buttons"][t]
            action=ids[keys[k]];raw=core.step(action)[0][0];cam.step(action)
    finally:
        if cam:cam.close()
        core.close()
    return images

def run():
    e=json.loads((OUT/"archived-replays-medium/seed-16247.json").read_text())["records"][0]
    p=BASE/f"confirmation/medium/guard/match-{e['seed']}.json";arms=("usual","guard")
    tracks=[frames(p,e,m) for m in arms];length=max(map(len,tracks))
    dest=OUT/"keep-the-passing-angle.mp4";tmp=dest.with_suffix(".partial.mp4")
    def text(frame,caption,x,y,size):
        cv2.putText(frame,caption,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(245,245,242),1,cv2.LINE_AA)
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x476","-r","10",
                "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],
                stdin=subprocess.PIPE) as proc,proc.stdin as sink:
        for j in range(length):
            canvas=np.full((476,1304,3),(34,31,27),np.uint8)
            text(canvas,"Same pass, two choices of aim",12,32,.92)
            text(canvas,"Medium 11v11   |   Half speed",982,31,.60)
            for x,track,title in zip((8,656),tracks,("Original play","Recheck before contact")):
                fr,label=track[min(j,len(track)-1)];canvas[76:436,x:x+640]=fr
                text(canvas,title,x,64,.73);text(canvas,label,x,464,.66)
            sink.write(canvas.tobytes()*(12 if j==7 else 15 if j==length-1 else 2))
    if proc.returncode:raise RuntimeError("Video encode failed")
    tmp.replace(dest);print(dest,flush=True)
if __name__=="__main__":run()
