"""Show an audited physical trap, immediate loss and the ensuing equalizer in the 3D replay."""
import json
import subprocess

import cv2
import numpy as np

from evaluate_inkling import simulator_slot
from match_store import load_match
from render_conceded_reels import clock, write_text
from render_lead_pass_choice import track
from test_contact_refresh import OUT


def main():
    folder=OUT/"own-half-contact-review"
    cases=json.loads((folder/"report.json").read_text())["records"]
    example=min((e for e in cases if e["first"] and e["kind"]=="brief_regain_without_kick" and
                 e["controlled_at_loss"] and "trap" in e["observed_contacts"]),key=lambda e:e["goal"]-e["origin_tick"])
    seed,goal,last,shirt=example["seed"],example["goal"],example["origin_tick"],example["shirt"]
    first=last-example["touch_ticks"]+1
    p=next(OUT.glob(f"*/current/match-{seed}.json"))
    game=load_match(p);rows=game["decisions"];start=first-19;end=goal+4
    with simulator_slot():
        frames=track(None,None,None,start,end,size=(960,540),path=p)
    dest=folder/"brief-regain.mp4";temp=dest.with_suffix(".partial.mp4")
    count=0
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","960x624","-r","15",
            "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)],
            stdin=subprocess.PIPE) as enc, enc.stdin as sink:
        for t,frame in enumerate(frames,start):
            s=rows[t]["state"];home,away=s["score"]
            im=np.full((624,960,3),(33,39,31),np.uint8);im[35:575]=frame
            write_text(im,"The first touch before the equalizer",12,25,.72)
            cv2.rectangle(im,(135,37),(455,73),(33,39,31),cv2.FILLED)
            write_text(im,f"{clock(t)}     INK {home} - {away} CPU",151,62,.65)
            if t<first:line=f"Opponent attack. Watch Inkling's #{shirt} near the ball."
            elif t<=last:line=f"#{shirt} traps it. A rival is {example['arrival_room']:.1f} m away at the first touch."
            elif t<goal:line=f"#{shirt} has lost the ball. No pass or clearance reached the ball."
            else:line=f"Equalizer. {(goal-last)/10:.1f} s of simulation after #{shirt}'s last control."
            write_text(im,line,12,608,.64)
            copies=19 if t==first else 17 if t==last+1 else 23 if t==goal else 3
            sink.write(im.tobytes()*copies);count+=copies
    assert enc.returncode==0
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
          "-show_entries","stream=codec_name,width,height,nb_read_frames","-of","json",str(temp)]))["streams"][0]
    assert (stream["codec_name"],stream["width"],stream["height"],int(stream["nb_read_frames"]))==("h264",960,624,count)
    temp.replace(dest);print(seed,first,last,goal,dest,count,flush=True)


if __name__=="__main__":main()
