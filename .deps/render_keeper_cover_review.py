"""Replay a chase and a brief recovery by the covering defender from the same match."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from compare_dribble_pursuit import ROOT
from match_store import load_match
from render_conceded_reels import clock, write_text
from render_lead_pass_choice import track
from shot_preparation import metres
from test_restart_mark_full_transfer import OUT


def main():
    reviewed=json.loads((OUT/"keeper-before-goals.json").read_text())["events"]
    examples=[e for e in reviewed if e["seed"]==18643]
    assert len(examples)==2 and all(e["races"] for e in examples)
    path=OUT/"development/usual/match-18643.json"
    game=load_match(path)
    dest=ROOT/"runs/charts/keeper-and-covering-defender.mp4"
    temp=dest.with_suffix(".partial.mp4")
    count=0
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","960x652","-r","10",
            "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",
            str(temp)],stdin=subprocess.PIPE) as enc, enc.stdin as stream:
        for e,title in zip(examples,["#6 chases their striker","#2 wins the ball briefly"],strict=True):
            cue=e["races"][0]["tick"];goal=e["goal_tick"];start=cue-12;end=goal+4
            images=track(None,e,None,start,end,size=(960,540),path=path)
            for j,pitch in enumerate(images,start):
                r=game["decisions"][j];s=r["state"];side,owner=s["possession"]
                canvas=np.full((652,960,3),(26,33,29),np.uint8)
                canvas[45:585]=pitch
                write_text(canvas,title,14,31,.83)
                write_text(canvas,"Medium 11v11  /  half speed",660,30,.63)
                action=r["action"].replace("_"," ")
                depth=metres(s["ours"][0])[0]+54.4
                write_text(canvas,f"{clock(j)}   @ #{s['active']}  {action}     Keeper {depth:.1f} m off line",14,611,.67)
                ball="Ball loose" if side==-1 else f"{'Our' if side==0 else 'Their'} #{owner} on the ball"
                write_text(canvas,f"{ball}     Score  {s['score'][0]} - {s['score'][1]}",14,639,.62)
                if j==cue:
                    write_text(canvas,f"Covering defender  #{e['races'][0]['defender']}",610,637,.65)
                repeat=12 if j==cue else 2
                for _ in range(repeat):
                    stream.write(canvas.tobytes());count+=1
    if enc.returncode:raise RuntimeError(enc.returncode)
    data=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=nb_frames,width,height,codec_name","-of","json",str(temp)]))["streams"][0]
    assert (int(data["nb_frames"]),data["width"],data["height"],data["codec_name"])==(count,960,652,"h264")
    temp.replace(dest);print(dest,count/10)


if __name__=="__main__":
    main()
