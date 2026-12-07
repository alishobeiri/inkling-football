"""Render three observed Inkling choices in the native game camera."""
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from defensive_intent import briefing
from evaluate_inkling import simulator_slot
from match_store import load_match,save
from render_restart_drop import text,WHITE,GOLD
from render_switch_pressure import capture
from test_defensive_intent import OUT


def examples():
    root=OUT/"development/high"
    for path in sorted(root.glob("match-*.json")):
        g=load_match(path)
        events={}
        for i,row in enumerate(g["decisions"][4:-23],4):
            cue=briefing(g,i)
            if not cue or row["reply"]!=cue[2]["button"]:
                continue
            phase=cue[2]["phase"]
            if phase in ("track","touch","high") and phase not in events:
                if phase=="high":
                    after=briefing(g,i+1)
                    if not after or after[2]["phase"]!="screen" or g["decisions"][i+1]["reply"]!=after[2]["button"]:
                        continue
                events[phase]=(i,cue[0])
        if len(events)==3:
            return g["seed"],events
    raise ValueError("No completed game yet contains all three decisions")


if __name__=="__main__":
    seed,events=examples()
    folder=OUT/"development"
    clip=OUT/"three-defensive-decisions.mp4"
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest=Path(tmp)/"replay.mp4"
        with subprocess.Popen(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","848x552",
                               "-r","20","-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","17",
                               "-pix_fmt","yuv420p","-movflags","+faststart",str(dest)],stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as pipe, simulator_slot(interactive=True):
                for phase,title in (("track","Start tracking a runner"),("touch","Press the first touch"),("high","Press high and screen the outlet")):
                    tick,prompt=events[phase]
                    shirt=re.search(r"#(\d+)",prompt)[1]
                    sub={"track":f"@ chooses a step toward their #{shirt}. Watch the next movement button.",
                         "touch":f"Their #{shirt} receives within reach. @ uses personal pressure.",
                         "high":f"Inkling calls a teammate to press. @ moves to screen their #{shirt}."}[phase]
                    for j,(s,button,pic) in enumerate(capture("high",tick,folder,seed,frames_after=23)):
                        canvas=np.full((552,848,3),(29,35,30),np.uint8)
                        text(canvas,title,22,37,1.,WHITE,2)
                        text(canvas,sub,22,65,.64)
                        canvas[78:475,20:828]=cv2.resize(pic,(808,397),interpolation=cv2.INTER_LINEAR)
                        offset=j-4
                        text(canvas,f"Controlled #{s['active']}    {button.replace('_',' ')}",22,508,.78,GOLD if not offset else WHITE,2)
                        text(canvas,f"Medium 11v11    Seed {seed}    Frame {tick+offset}",23,536,.56)
                        text(canvas,f"{offset/10:+.1f} s",733,508,.72)
                        pipe.write(canvas.tobytes()*(22 if not offset else 3))
        if encoder.returncode:
            raise RuntimeError("Replay encoding failed")
        dest.replace(clip)
    save(OUT/"three-defensive-decisions.json",dict(seed=seed,events=events))
    print(clip,seed,events,flush=True)
