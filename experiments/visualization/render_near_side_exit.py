"""Render the central pass against the tested near-side ground pass from the same trap."""
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np
from compare_first_touch_exits import OUT
from finish_ground_outlet_matches import setup
from football_loop import state
from match_store import load_match
from render_conceded_reels import clock,write_text
from render_ground_outlet_shape import PATH,SEED
from render_lead_pass_choice import track


def main():
    records={r["mode"]:r for r in json.loads((OUT/"trial"/f"seed-{SEED}.json").read_text())["records"]}
    start,end=512,566;opened=518;arms=("inside","near_side_short")
    game=load_match(PATH);env,keys,ids=setup(game,PATH);frames={};captions={}
    try:
        raw=env.reset()[0]
        for r in game["decisions"][:opened]:raw=env.step(ids[r["action"]])[0][0]
        initial=state(raw,12,game["features"]);snap=env.get_state()
        for arm in arms:
            rec=records[arm];trace=[];phases=[];s=initial;env.set_state(snap)
            for age,k in enumerate(rec["buttons"]):
                i=opened+age;trace.append(dict(frame=i,state=s,action=keys[k]))
                raw=env.step(ids[keys[k]])[0][0];s=state(raw,12,game["features"])
                if s["possession"][0]>=0 and s["possession"]!=initial["possession"]:
                    phases.append((i+1,s["possession"]))
            assert json.loads(json.dumps(s["score"]))==rec["final_score"]
            assert phases[0]==(rec["first"]["tick"],[rec["first"]["team"],rec["first"]["shirt"]])
            if arm=="near_side_short":
                assert [(k["tick"],k["target"]) for k in rec["kicks"][:2]]==[(525,2),(539,7)]
                intercepted=next((t,p) for t,p in phases if t>539 and p!=[0,2])
                assert intercepted==(556,[1,5])
                captions[arm]=intercepted[0]
            frames[arm]=track(PATH.parents[2],dict(seed=SEED),"usual",start,end,trace[:end-opened+1])
    finally:env.close()
    dest=OUT/"central-or-wide-ground-pass.mp4";tmp=dest.with_suffix(".partial.mp4");count=0
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x498","-r","20","-i","pipe:0",
         "-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
        for i in range(start,end+1):
            im=np.full((498,1304,3),(31,34,29),np.uint8)
            write_text(im,"Two exits from the same first touch",10,33,.86)
            write_text(im,"Medium 11v11  |  Half speed",963,30,.62)
            for col,arm in zip((8,656),arms):
                write_text(im,"Inside pass suggested by the old prompt" if arm=="inside" else "Short pass toward the near touchline",col,67,.70)
                im[77:437,col:col+640]=frames[arm][i-start]
                cv2.rectangle(im,(col+98,78),(col+303,101),(31,38,30),cv2.FILLED)
                write_text(im,f"{clock(i)}   INK 1 - 0 CPU",col+102,96,.48)
                if i<opened:msg="#6 receives under pressure."
                elif arm=="inside":
                    msg=("Inkling turns for the central pass." if i<526 else "#6 plays to #4." if i<538 else
                         "Opponent #8 wins the ball." if i<=542 else "Opponent #8 shoots." if i<=551 else "The keeper saves.")
                else:
                    msg=("The test sets a wide turn and a short pass." if i<526 else "#6 plays toward #2 near the touchline." if i<535
                         else "#2 controls." if i<=539 else "#2 plays another ground pass toward #7."
                         if i<captions[arm] else "Opponent #5 intercepts the second pass.")
                write_text(im,msg,col+2,472,.60)
            reps=24 if i in (518,534) else 4
            pipe.write(im.tobytes()*reps);count+=reps
    assert enc.returncode==0
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
         "-show_entries","stream=nb_read_frames,codec_name,duration","-of","json",str(tmp)]))["streams"][0]
    assert int(probe["nb_read_frames"])==count and probe["codec_name"]=="h264"
    tmp.replace(dest);print(dest,probe,flush=True)


if __name__=="__main__":main()
