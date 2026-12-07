"""Render one uninterrupted five-pass attack from the hosted player's recorded native inputs."""
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from circulation import briefing
from evaluate_inkling import simulator_slot
from match_store import load_match,save
from render_restart_drop import GOLD,WHITE,text
from render_switch_pressure import capture
from test_circulation import OUT


if __name__=="__main__":
    seed,opening,end=13168,2107,2237
    g=load_match(OUT/"development/draw"/f"match-{seed}.json")
    rows=g["decisions"]
    assert briefing(g,opening)[2]["key"]==rows[opening]["reply"]=="R"
    arrivals=[(2123,4),(2140,7),(2165,9),(2188,2),(2198,9)]
    passed=[(2110,"p"),(2123,"h"),(2142,"h"),(2176,"p"),(2189,"p")]
    for (t,shirt),(k,key) in zip(arrivals,passed,strict=True):
        assert rows[t]["state"]["possession"]==[0,shirt] and rows[k]["reply"]==key
    assert rows[2214]["reply"]=="s" and all(r["state"]["possession"][0]!=1 for r in rows[opening:end])
    with simulator_slot(interactive=True):
        frames=capture("draw",opening,OUT/"development",seed,frames_after=end-opening)
    destination=OUT/"five-pass-attack.mp4"
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=Path(tmp)/"clip.mp4"
        args=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","840x532","-r","20","-i","pipe:0",
              "-an","-c:v","libx264","-crf","17","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder, encoder.stdin as pipe:
            for j,(s,button,pic) in enumerate(frames):
                tick=opening-4+j
                chain=[3,*[n for t,n in arrivals if t<=tick]]
                canvas=np.full((532,840,3),(24,32,27),np.uint8)
                text(canvas,"Five passes to a shot",18,37,.98,WHITE,2)
                text(canvas,"Medium 11v11     Inkling leads 3-0",453,35,.61)
                canvas[52:446,20:820]=cv2.resize(pic,(800,394),interpolation=cv2.INTER_LINEAR)
                text(canvas,"   >   ".join(f"#{n}" for n in chain),21,478,.77,GOLD,2)
                label=f"Controlled #{s['active']}    {button.replace('_',' ')}"
                text(canvas,label,21,514,.67)
                text(canvas,f"{len(chain)-1} / 5 completed",606,512,.61)
                pipe.write(canvas.tobytes()*2)
        if encoder.returncode:
            raise RuntimeError("Match replay encoding failed")
        path.replace(destination)
    save(OUT/"five-pass-attack.json",dict(seed=seed,start=opening-4,end=end-1,receivers=arrivals,
         buttons=passed,shot=2214,source="development/draw"))
    print(destination,flush=True)
