"""Show the first different defensive run, the equalizer and the counterattack on the same clock."""
import json
import subprocess

import cv2
import numpy as np

from hard_evals import TRIALS, check, verified_game
from render_conceded_reels import clock, write_text
from render_lead_pass_choice import track


def main():
    seed,start,choice,equalizer,second,end = 172116938,1987,2000,2190,2325,2334
    trial=TRIALS/"protect-clean-lead-v1"
    paths=[TRIALS/"defender-trailing-ball-v1/screen-1/current",trial/"screen-1/challenger"]
    games=[verified_game(p,seed) for p in paths]
    a,b=[g["decisions"] for g in games]
    check(a[choice]["state"]==b[choice]["state"] and [a[choice]["reply"],b[choice]["reply"]]==["4","7"],
          "Different opening decision")
    check(a[equalizer]["state"]["score"]==[1,1] and b[equalizer]["state"]["score"]==[1,0] and
          b[second]["state"]["score"]==[2,0],"Changed scoring sequence")
    clips=[track(None,{"seed":seed},"",start,end,size=(480,270),path=p/f"match-{seed}.json") for p in paths]
    file=trial/"protecting-a-one-goal-lead.mp4"
    stage=file.with_suffix(".partial.mp4")
    args=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","984x376","-r","15",
          "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(stage)]
    count=0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc, proc.stdin as pipe:
        for i in range(start,end+1):
            frame=np.full((376,984,3),(31,39,30),np.uint8)
            write_text(frame,"Defending a 1-0 lead",8,25,.76)
            for side,(x,rows,clip,title) in enumerate(zip((8,496),(a,b),clips,("Original player","Coached while leading"),strict=True)):
                write_text(frame,title,x,49,.64)
                frame[56:326,x:x+480]=clip[i-start]
                cv2.rectangle(frame,(x+68,57),(x+218,78),(34,42,29),cv2.FILLED)
                score=rows[i]["state"]["score"]
                write_text(frame,f"{score[0]} - {score[1]}     {clock(i)}",x+72,73,.49)
                if i<choice:
                    label="Same position. Their #10 has the ball."
                elif i<choice+20:
                    label=["#2 runs directly left","#2 retreats diagonally"][side]
                elif i==equalizer:
                    label=["Opponent equalizes","Still leading 1-0"][side]
                elif i>=second:
                    label=["Full-time result 1-2","Second goal. Full-time result 2-0"][side]
                else:
                    team,shirt=rows[i]["state"]["possession"]
                    label="Ball loose" if team<0 else ("Our" if team==0 else "Their")+f" #{shirt} in possession"
                write_text(frame,label,x,355,.59)
            repeats=16 if i in (choice,equalizer,second) else 1
            pipe.write(frame.tobytes()*repeats)
            count+=repeats
    check(proc.returncode==0,"Video encoding failed")
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames,width,height,codec_name","-of","json",str(stage)]))["streams"][0]
    check(int(meta["nb_read_frames"])==count and (meta["width"],meta["height"],meta["codec_name"])==(984,376,"h264"),
          "Incomplete comparison video")
    stage.replace(file)
    print(file,count,flush=True)


if __name__=="__main__":
    main()
