"""Render actual baseline and lead-aware match traces side by side, checking each frame."""
import json,subprocess
import cv2
import numpy as np
from compare_leading_offsides import OUT
from football_loop import football,state
from match_store import load_match
from phase_controls import native_controls,options
from render_conceded_reels import clock,write_text

def track(root,event,arm,start,end,alternative_rows=(),size=(640,360),path=None,features=None):
    if path is None:
        path=root/"medium"/arm/f"match-{event['seed']}.json"
    g=load_match(path);fs=g["features"] if features is None else features;rows=g["decisions"]
    for row in alternative_rows:
        rows[row["frame"]]=row
    native,ids,_=native_controls(*options(fs))
    kwargs=dict(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
        other_config_options=dict(action_set=native,game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,render_resolution_x=960,render_resolution_y=540))
    core=football.create_environment(**kwargs);cam=None;frames=[]
    try:
        raw=core.reset()[0]
        for r in rows[:start]:raw=core.step(ids[r["action"]])[0][0]
        cam=football.create_environment(**kwargs,render=True);cam.reset();cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
        for i in range(start,end+1):
            expected=rows[i]["state"];assert state(raw,g["view"],fs)==expected
            view=cam.unwrapped.observation()[0]
            if state(view,g["view"],fs)!=expected:
                cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array");view=cam.unwrapped.observation()[0]
            assert state(view,g["view"],fs)==expected
            frames.append(cv2.resize(cv2.cvtColor(view["frame"],cv2.COLOR_RGB2BGR),size,interpolation=cv2.INTER_AREA))
            if i<end:
                action=ids[rows[i]["action"]];raw=core.step(action)[0][0];cam.step(action)
    finally:
        if cam:cam.close()
        core.close()
    return frames

def main():
    root=OUT/"development";arms=("usual","score")
    cases=json.loads((root/"score-first-pass-outcomes.json").read_text())["events"]
    e=next(e for e in cases if e["outcomes"]["usual"][0]=="offside" and e["outcomes"]["score"][0]=="completed")
    i=e["tick"];prior,after=[e["outcomes"][m][1] for m in arms]
    seed=e["seed"];shirt=e["shirt"];receiver=e["outcomes"]["score"][2]
    assert any(r["awarded_to"]==1 and r["decision"]==prior-1 for r in json.loads((root/"referee"/f"medium-usual-match-{seed}.json").read_text())["offsides"])
    tracks=[track(root,e,m,i-12,last) for m,last in zip(arms,[prior,after])]
    dst=OUT/"protect-the-lead-pass.mp4";tmp=dst.with_suffix(".partial.mp4");frames=0
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x484","-r","10","-i","pipe:0","-an",
        "-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for j in range(max(map(len,tracks))):
            image=np.full((484,1304,3),(27,35,30),np.uint8)
            write_text(image,f"Protecting a 1-0 lead at {clock(i)}",10,34,.89)
            write_text(image,"Medium 11v11  |  Half speed",1008,31,.6)
            for x,track_,title,choice,finish in zip((8,656),tracks,("Original choice","Recheck the short pass"),
                    (f"#{shirt} requests the forward pass",f"#{shirt} turns toward support"),("Offside. Free kick to the opponent.",f"Onside. Our #{receiver} receives the ball.")):
                write_text(image,title,x,65,.71)
                at=min(j,len(track_)-1)
                image[77:437,x:x+640]=track_[at]
                # The renderer restores the pitch but its scoreboard widget retains the reset score.
                # Draw the score and clock from the verified match trace in the same location.
                cv2.rectangle(image,(x+98,79),(x+307,102),(34,42,29),cv2.FILLED)
                home,away=e["score"]
                write_text(image,f"{clock(i-12+at)}  INK {home} - {away} CPU",x+104,96,.44)
                caption="Before the pass decision" if j<12 else choice if j<len(track_)-1 else finish
                write_text(image,caption,x,466,.65)
            copies=11 if j==12 else 18 if j==max(map(len,tracks))-1 else 2
            sink.write(image.tobytes()*copies);frames+=copies
    assert enc.returncode==0
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries","stream=nb_read_frames,width,height,codec_name","-of","json",str(tmp)]))["streams"][0]
    assert int(probe["nb_read_frames"])==frames and (probe["width"],probe["height"],probe["codec_name"])==(1304,484,"h264")
    tmp.replace(dst);print(dst,frames,flush=True)
if __name__=="__main__":main()
