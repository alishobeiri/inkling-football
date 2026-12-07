"""Show the original and one-switch continuations of the verified upfield breakaway side by side."""
import json
from math import dist
from pathlib import Path
import subprocess

import cv2
import numpy as np

from evaluate_inkling import simulator_slot
from evaluate_the_upfield_switch import outcome
from finish_ground_outlet_matches import setup
from football_loop import state
from hard_evals import check,read,verified_game
from play_defensive_context_through_full_time import study
from render_conceded_reels import write_text
from render_lead_pass_choice import track
from replay_box_entry_choices import fixtures
from shot_preparation import metres
from trace_the_sprint_players_matches import load,trace_path


def main():
    root=study("switch-upfield-player")
    r=read(root/"observed-transition.json")
    seed,t=r["seed"],r["tick"]
    path=next(p for p in fixtures()["public"] if p.stem==f"match-{seed}")
    g=verified_game(path.parent,seed)
    d=load(trace_path("public",path))
    start,end=t-12,t+80
    arms={}
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for b in d["tape"][:t]:
                raw=env.step(ids[keys[b]])[0][0]
            check(state(raw,g["view"],g["features"])==d["states"][t],"Different starting pitch")
            snap=env.get_state()
            for label,button in (("usual",d["tape"][t]),("switch","w")):
                env.set_state(snap)
                tape=[*d["tape"][:end+1]]
                tape[t]=button
                future=[state(env.step(ids[keys[b]])[0][0],g["view"],g["features"]) for b in tape[t:end]]
                check(outcome(d["states"][t],future)==r["arms"][label],"Footage differs from scored continuation")
                states=[*d["states"][:t+1],*future]
                rows=[dict(frame=i,action=keys[b],state=s) for i,(s,b) in enumerate(zip(states,tape,strict=True))]
                arms[label]=dict(states=states,rows=rows)
        finally:
            env.close()
        for a in arms.values():
            a["clip"]=track(None,{},None,start,end,a["rows"],path=path)
    dest=root/"switching-to-the-breakaway.mp4"
    stage=dest.with_suffix(".partial.mp4")
    frames=0
    args=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x464","-r","10",
          "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p",
          "-movflags","+faststart",str(stage)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for i in range(start,end+1):
            canvas=np.full((464,1304,3),(29,35,31),np.uint8)
            write_text(canvas,"A through ball bypasses #9",9,31,.91)
            write_text(canvas,"Same Hard match   |   One different input   |   Half speed",652,30,.63)
            for x,(name,a) in zip((8,656),arms.items(),strict=True):
                s=a["states"][i]
                title="Keep controlling #9" if name=="usual" else "Request a switch"
                write_text(canvas,title,x,65,.75)
                canvas[77:388,x:x+640]=a["clip"][i-start][39:350]
                n=s["active"]
                gap=dist(metres(s["ours"][n]),metres(s["ball"]))
                write_text(canvas,f'Controlled #{n}   |   {gap:.1f} m to ball   |   Score {s["score"][0]} - {s["score"][1]}',x,418,.65)
                message="Same approach" if i<t else ("Decision" if i==t else f'{(i-t)/10:.1f} s after input')
                write_text(canvas,message,x,450,.61)
            repeats=12 if i in (t,t+1,r["first_concession"]) else 2
            sink.write(canvas.tobytes()*repeats)
            frames+=repeats
    check(enc.returncode==0,"Replay encoding failed")
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
            "-show_entries","stream=nb_read_frames,width,height,codec_name","-of","json",str(stage)]))["streams"][0]
    check((stream["codec_name"],stream["width"],stream["height"],int(stream["nb_read_frames"]))==
          ("h264",1304,464,frames),"Incomplete comparison video")
    stage.replace(dest)
    print(dest,frames,flush=True)


if __name__=="__main__":
    main()
