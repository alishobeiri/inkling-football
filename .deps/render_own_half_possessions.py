"""Align two actual recoveries from one fresh match at their first owned frame."""
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from audit_own_half_losses import OUT
from branch_runner_or_carrier import ROOT
from evaluate_inkling import simulator_slot
from render_restart_drop import GOLD, WHITE, text
from render_switch_pressure import capture


def situation(column, elapsed):
    if elapsed < 0:
        return "Loose ball coming toward our defender"
    if column == 0:
        if elapsed < 2:
            return "Our #3 wins the ball"
        if elapsed < 44:
            return "Their #7 takes it back after 0.2 seconds"
        return "Their #7 scores"
    if elapsed < 20:
        return "Our #5 recovers and plays up the touchline"
    if elapsed < 35:
        return "Our #8 receives and passes inside"
    if elapsed < 45:
        return "Our #6 receives and carries forward"
    return "Our #6 crosses halfway in possession"


if __name__ == "__main__":
    folder = ROOT / "runs/staged-reliability/medium/20261203T002719905202Z"
    seed = 235514423
    with simulator_slot(interactive=True):
        clips = [capture(folder.name, tick, folder.parent, seed, frames_after=49) for tick in (1102,481)]
    for col, elapsed, expected in ((0,0,[0,3]), (0,2,[1,7]), (1,0,[0,5]), (1,20,[0,8]), (1,35,[0,6])):
        assert clips[col][elapsed+4][0]["possession"] == expected
    assert clips[0][44+4][0]["score"] == [0,1]
    assert clips[1][45+4][0]["ball"][0] >= 0 and clips[1][44+4][0]["ball"][0] < 0
    assert all(s["possession"][0] != 1 and s["mode"] == "normal" for s,_,_ in clips[1][4:])
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / "two-recoveries.mp4"
        cmd = ["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x492","-r","20",
               "-i","pipe:0","-an","-c:v","libx264","-crf","17","-threads","2","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(path)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder, encoder.stdin as pipe:
            for frame, pair in enumerate(zip(*clips)):
                elapsed = frame - 4
                canvas = np.full((492,1240,3),(26,32,27),np.uint8)
                text(canvas,"Two recoveries in our own half",14,35,.91,WHITE,2)
                text(canvas,"Two plays from the same medium match",738,34,.68)
                for col, (s,action,pic) in enumerate(pair):
                    x = 14 + col*612
                    text(canvas,("Giveaway in the middle","Exit up the wing")[col],x,81,.82,GOLD,2)
                    canvas[98:393,x:x+600] = pic
                    text(canvas,situation(col,elapsed),x,429,.67,WHITE,2)
                    text(canvas,f"Controlled #{s['active']}    {action.replace('_',' ')}",x,465,.60)
                repeat = 21 if elapsed in (0,2,45) else 3
                pipe.write(canvas.tobytes()*repeat)
        if encoder.returncode:
            raise RuntimeError("Encoding the match replay failed")
        path.replace(OUT / "two-recoveries.mp4")
