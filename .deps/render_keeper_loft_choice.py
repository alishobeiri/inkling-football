"""Show a goalkeeper's two verified branches from the same native position."""
import json
import sqlite3
import subprocess
import cv2
import numpy as np

from replay_backward_flights import CACHE,DEST,OUT,SOURCE,WINDOW
from backward_loft import SYSTEM
from football_loop import football,state
from match_store import load_match
from phase_controls import options,native_controls,keys_for
from player_context import messages_at
from sampling_protocol import policy_id


def track(path,case,mode):
    game=load_match(path)
    fs,seed,rows=game["features"],game["seed"],game["decisions"]
    features=fs if mode=="usual" else dict(fs,backward_loft=dict(mode=mode,system=SYSTEM))
    start=case["tick"]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    name,ids,_=native_controls(*options(fs))
    buttons=keys_for(*options(fs))
    config=dict(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
                other_config_options=dict(game_engine_random_seed=seed,episode_number=seed%2,action_set=name,
                                          render_resolution_x=960,render_resolution_y=540))
    env=football.create_environment(**config)
    camera=None
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    images=[]
    try:
        raw=env.reset()[0]
        pre=start-8
        for row in rows[:pre]:raw=env.step(ids[row["action"]])[0][0]
        camera=football.create_environment(**config,render=True)
        camera.reset();camera.set_state(env.get_state());camera.disable_render();camera.render("rgb_array")
        history=rows[:pre].copy()
        first_score=rows[start]["state"]["score"]
        for tick in range(pre,start+WINDOW+1):
            s=state(raw,12,fs)
            if tick<=start or mode=="usual":assert s==rows[tick]["state"]
            camera_view=camera.unwrapped.observation()[0]
            if state(camera_view,12,fs)!=s:
                camera.set_state(env.get_state());camera.disable_render();camera.render("rgb_array")
                camera_view=camera.unwrapped.observation()[0]
            assert state(camera_view,12,fs)==s
            history.append(dict(frame=tick,state=s))
            terminal=s["score"]!=first_score or tick==start+WINDOW
            if terminal:caption="Inkling scores" if s["score"][0]>first_score[0] else "Goal against" if s["score"][1]>first_score[1] else "End of sequence"
            else:
                if tick<start or mode=="usual":key=rows[tick]["reply"]
                else:
                    system,user=messages_at(dict(game,features=features,decisions=history),len(history)-1)
                    q=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system["content"]),user["content"])).fetchone()
                    assert q
                    key=json.loads(q[0])["key"]
                action=buttons[key]
                history[-1].update(reply=key,action=action)
                caption=f"Controlled #{s['active']}   |   {action.replace('_',' ')}"
            frame=cv2.cvtColor(camera_view["frame"][50:,:,:],cv2.COLOR_RGB2BGR)
            images.append((cv2.resize(frame,(600,306),interpolation=cv2.INTER_AREA),caption))
            if terminal:break
            raw=env.step(ids[action])[0][0]
            camera.step(ids[action])
        expected=case["outcomes"][mode]
        assert [b-a for b,a in zip(s["score"],first_score)]==[expected["gf"],expected["ga"]]
    finally:
        if camera:camera.close()
        env.close()
        db.close()
    return images


def text(im,v,x,y,size=.68):
    cv2.putText(im,v,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(239,241,239),1,cv2.LINE_AA)


def main():
    path=SOURCE/"hard/usual/match-15707.json"
    case=next(r for r in json.loads((DEST/"hard/seed-15707.json").read_text())["records"] if r["observed"]["frame"]==315)
    tracks=[track(path,case,k) for k in ("usual","ground")]
    dest=OUT/"keeper-lob-or-outlet.mp4"
    temporary=dest.with_suffix(".partial.mp4")
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1240x442","-r","10",
                           "-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","fast","-crf","18","-pix_fmt",
                           "yuv420p","-movflags","+faststart",str(temporary)],stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
        for j in range(max(map(len,tracks))+12):
            im=np.full((442,1240,3),(35,39,33),np.uint8)
            text(im,"Keeper under pressure",14,35,.92)
            text(im,"Inkling vs. Hard CPU",960,34,.65)
            for x,title,frames in zip((14,626),("Existing prompt","Ground outlet prompt"),tracks):
                shot,caption=frames[min(j,len(frames)-1)]
                text(im,title,x,72)
                im[86:392,x:x+600]=shot
                text(im,caption,x,425)
            pipe.write(im.tobytes())
    if enc.returncode:raise RuntimeError("Encoding failed")
    temporary.replace(dest)


if __name__=="__main__":main()
