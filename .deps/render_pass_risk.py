"""Show a costly square pass and a scoring lofted cross from two audited medium matches."""
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from evaluate_inkling import simulator_slot
from fit_pass_counter_risk import OUT,fixtures
from render_switch_pressure import capture,text,WHITE,GOLD


def main():
    cases=[
        (11105,2181,9,33,"A square pass near our box",
         "Our #7 plays inside. Their #6 intercepts and scores.",[1,6],[1,1]),
        (11193,2277,20,31,"A lofted cross from the wing",
         "Our #8 crosses from wide. Our #1 meets it and shoots.",[0,1],[5,0])]
    paths={int(p.stem.split("-")[-1]):p for p in fixtures()}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        movie=Path(tmp)/"passes.mp4"
        command=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","780x528","-r","20",
                 "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as enc,enc.stdin as pipe,simulator_slot(interactive=True):
            for seed,start,touch,goal,title,note,owner,score in cases:
                path=paths[seed]
                frames=capture(path.parent.name,start,path.parent.parent,seed,goal+1)
                assert frames[4+touch][0]["possession"]==owner and frames[-1][0]["score"]==score
                for j,(s,button,pic) in enumerate(frames):
                    canvas=np.full((528,780,3),(28,34,29),np.uint8)
                    text(canvas,title,20,39,.94,WHITE,2)
                    text(canvas,"Inkling  |  Medium 11v11",21,73,.63,GOLD)
                    before_goal=j==len(frames)-1 and abs(s["ball"][0])<.01
                    frame=frames[j-1][2] if before_goal else pic
                    canvas[89:443,30:750]=cv2.resize(frame,(720,354),interpolation=cv2.INTER_LINEAR)
                    text(canvas,note,20,475,.67,WHITE)
                    text(canvas,f"Inkling {s['score'][0]} - {s['score'][1]} CPU",20,508,.64,GOLD,2)
                    side,n=s["possession"]
                    label="Goal" if j==len(frames)-1 else "Ball in flight" if side<0 else f"Our #{n} on the ball" if side==0 else f"Their #{n} on the ball"
                    text(canvas,label,520,508,.64)
                    repeats=22 if j in (4,4+touch,len(frames)-1) else 3
                    pipe.write(canvas.tobytes()*repeats)
        if enc.returncode:
            raise RuntimeError("Could not encode the two pass examples")
        movie.replace(OUT/"two-passing-decisions.mp4")


if __name__=="__main__":
    main()
