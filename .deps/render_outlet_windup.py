"""Show two hosted players making different follow-up decisions after the same pass request."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from evaluate_inkling import simulator_slot
from match_store import load_match
from render_restart_drop import GOLD,WHITE,text
from render_switch_pressure import capture
from test_outlet_windup import OUT


if __name__=="__main__":
    seed,first=14598,1150
    modes=("regular","hold")
    games=[load_match(OUT/"development"/m/f"match-{seed}.json") for m in modes]
    a,b=[g["decisions"] for g in games]
    assert a[:first]==b[:first] and a[first]["state"]==b[first]["state"]
    assert a[first-1]["action"]==b[first-1]["action"]=="short_pass"
    assert a[first]["action"]=="short_pass" and b[first]["action"]=="bottom"
    assert a[first+29]["state"]["possession"]==[0,4] and b[first+13]["state"]["possession"]==[1,6]
    with simulator_slot(interactive=True):
        clips=[capture(m,first,OUT/"development",seed,frames_after=37) for m in modes]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest=Path(tmp)/"clip.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x500","-r","20","-i","pipe:0",
             "-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
            for frame,pair in enumerate(zip(*clips)):
                t=frame-4
                canvas=np.full((500,1240,3),(24,31,28),np.uint8)
                text(canvas,"Our #8 starts a short pass in our half",14,37,.89,WHITE,2)
                text(canvas,"Medium 11v11",1032,35,.68)
                for col,(s,action,pic) in enumerate(pair):
                    x=14+col*612
                    text(canvas,("Current player","Keep the original aim")[col],x,82,.78,GOLD,2)
                    canvas[98:393,x:x+600]=pic
                    team,n=s["possession"]
                    play="Ball in flight" if team==-1 else ("Our" if team==0 else "Their")+f" #{n} has the ball"
                    if t==-1:
                        play="Our #8 presses short pass"
                    elif t==0:
                        play=("Our #8 presses short pass again","Our #8 holds the direction toward #7")[col]
                    elif col==0 and t>=29:
                        play="Our #4 received the pass"
                    elif col==1 and t>=13:
                        play="Their #6 intercepted the pass"
                    text(canvas,play,x,430,.67,WHITE,2)
                    text(canvas,f"Inkling {s['score'][0]} - {s['score'][1]} CPU     Elapsed {t/10:+.1f} s",x,470,.62)
                repeat=18 if t in (-1,0,13,29) else 3
                pipe.write(canvas.tobytes()*repeat)
        if enc.returncode:
            raise RuntimeError("Encoding the defensive passing replay failed")
        dest.replace(OUT/"the-second-pass-button.mp4")
