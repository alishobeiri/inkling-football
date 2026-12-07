"""Show a verified scoring sequence where an opponent reaches the ball just before a requested pass."""
import json
import subprocess

import numpy as np
from confirm_spaced_clean_results import OUT
from evaluate_inkling import simulator_slot
from match_store import load_match,save
from render_conceded_reels import clock,write_text
from render_lead_pass_choice import track


def main():
    seed=19678;p=next(OUT.glob("*/warning/match-19678.json"));g=load_match(p);rows=g["decisions"]
    record=next(e for e in json.loads((OUT/"physical-first-second.json").read_text())["records"]["warning"]
                if e["seed"]==seed and e["first"])
    loss=record["origin_tick"];receipt=loss-record["touch_ticks"]+1;goal=record["goal"]
    native=json.loads((p.parent/"physical-contacts"/p.name).read_text())
    assert native["score"]==g["score"] and rows[receipt]["state"]["possession"]==[0,8]
    requests=[i for i in range(receipt,loss+1) if rows[i]["reply"]=="p"];assert len(requests)==7
    rival=next(e for e in native["touches"] if e["team"]==1 and receipt<=e["tick"]<=loss+1)
    kick=next(e for e in native["touches"] if receipt<=e["tick"] and e["team"]==0 and e["shirt"]==8 and e["action"]=="short pass" and e["type"]=="kicked")
    assert rival["shirt"]==7 and kick["tick"]==rival["tick"]+1
    retake=next(e for e in native["touches"] if e["tick"]>kick["tick"])
    assert retake["team"]==1 and retake["shirt"]==7
    shot=next(e for e in native["touches"] if retake["tick"]<e["tick"]<=goal and e["action"]=="shot")
    assert shot["team"]==1 and shot["shirt"]==5 and rows[goal]["state"]["score"]==[0,1]
    start=receipt-15;end=goal+5
    with simulator_slot():frames=track(None,None,None,start,end,path=p,size=(800,450))
    dest=OUT/"short-pass-after-challenge.mp4";tmp=dest.with_suffix(".partial.mp4");count=0
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","800x568","-r","15","-i","pipe:0",
                          "-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
        for tick,frame in zip(range(start,end+1),frames,strict=True):
            canvas=np.full((568,800,3),(35,40,30),np.uint8);canvas[42:492]=frame
            write_text(canvas,"A short pass under pressure",14,29,.79);write_text(canvas,"Hard 11v11",666,28,.60)
            if tick<receipt:caption="Watch our #8 receive the ball in our own half."
            elif tick<requests[0]:caption="Our #8 receives with an opponent 1.4 m away."
            elif tick<=rival["tick"]:caption=f"Our #8 requests a short pass ({sum(t<=tick for t in requests)} of 7 buttons)."
            elif tick==kick["tick"]:caption="Their #7 touched first. Our #8 kicks 0.1 s later."
            elif tick<retake["tick"]:caption="The ball is loose after the late kick."
            elif tick<shot["tick"]:caption="Their #7 takes the ball back. Follow the attack through the middle."
            elif tick<goal:caption="Their #5 shoots."
            else:caption="Goal. The 0-0 game becomes 0-1."
            write_text(canvas,caption,13,522,.61)
            write_text(canvas,f"{clock(tick)}   |   @ #{rows[tick]['state']['active']}    "
                       f"|   Button: {rows[tick]['action'].replace('_',' ')}",13,550,.53)
            copies=14 if tick in (receipt,kick["tick"],retake["tick"],goal) else 2
            pipe.write(canvas.tobytes()*copies);count+=copies
    assert enc.returncode==0
    metadata=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=codec_name,width,height,nb_frames","-of","json",str(tmp)]))["streams"][0]
    assert metadata["codec_name"]=="h264" and int(metadata["nb_frames"])==count
    tmp.replace(dest);save(OUT/"short-pass-after-challenge.json",dict(seed=seed,requests=requests,rival=rival,kick=kick,
        retake=retake,shot=shot,goal=goal,clip=metadata));print(dest,count,flush=True)


if __name__=="__main__":main()
