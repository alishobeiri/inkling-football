"""Show two confirmed short-pass recipients from an identical midfield situation."""
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np

from compare_dribble_pursuit import ROOT
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from football_loop import state
from match_store import load_match
from render_conceded_reels import clock, write_text
from render_lead_pass_choice import track
from test_pass_value_by_receiver import OUT, NEW, fixtures


def paths_for_branches(path, record, start, end):
    g=load_match(path)
    env, keys, ids=setup(g,path)
    result=[]
    try:
        raw=env.reset()[0]
        for row in g["decisions"][:start]:
            raw=env.step(ids[row["action"]])[0][0]
        snap=env.get_state()
        for arm in (record["arms"][0],record["arms"][3]):
            env.set_state(snap)
            raw=env.unwrapped.observation()[0]
            rows=[]; receipt=None
            for t in range(start,end+1):
                age=t-record["tick"]
                s=state(raw,12,g["features"])
                if age<=0:
                    assert s==g["decisions"][t]["state"]
                elif str(age) in arm["checks"]:
                    assert state_hash(s)==arm["checks"][str(age)]
                if age>6 and receipt is None and s["possession"]==[0,arm["shirt"]]:
                    receipt=t
                key=g["decisions"][t]["reply"] if age<0 else arm["buttons"][age]
                rows.append(dict(frame=t,state=s,action=keys[key]))
                if t<end:
                    raw=env.step(ids[keys[key]])[0][0]
            assert receipt is not None and rows[-1]["state"]["score"]==[
                record["initial_score"][k]+sum(a<=end-record["tick"] and side==k for a,side in arm["events"]) for k in (0,1)]
            result.append((rows,receipt))
    finally:
        env.close()
    return result


def render():
    seed=17661
    p=next(p for p in fixtures(NEW) if p.stem==f"match-{seed}")
    [r]=json.loads((OUT/NEW/f"seed-{seed}.json").read_text())["records"]
    audit=next(v for v in json.loads((OUT/"new-recipients.json").read_text())["cases"] if v["seed"]==seed)
    assert [audit["options"][j]["actual"] for j in (0,3)]==[1,2]
    assert [audit["options"][j]["release"] for j in (0,3)]==[6,6]
    assert r["tick"]==1769 and r["arms"][0]["thirty"]==[0,0] and r["arms"][3]["thirty"]==[1,0]
    t=r["tick"];start=t-7;end=t+103
    with simulator_slot():
        branches=paths_for_branches(p,r,start,end)
        recordings=[track(None,None,None,start,end,rows,path=p) for rows,_ in branches]
    dest=ROOT/"runs/charts/two-midfield-outlets.mp4";temp=dest.with_suffix(".partial.mp4")
    count=0
    titles=["#1  Right midfielder in our defensive third", "#2  Centre-forward in central midfield"]
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x480",
            "-r","15","-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(temp)], stdin=subprocess.PIPE) as enc, enc.stdin as stream:
        for i in range(start,end+1):
            im=np.full((480,1304,3),(32,39,31),np.uint8)
            write_text(im,"Two short passes from the same position",9,32,.88)
            write_text(im,"Medium 11v11",1120,29,.59)
            for j,(pos,frames,(rows,receipt)) in enumerate(zip((8,656),recordings,branches)):
                idx=i-start
                write_text(im,titles[j],pos,65,.68)
                im[76:436,pos:pos+640]=frames[idx]
                cv2.rectangle(im,(pos+98,77),(pos+312,102),(33,40,31),cv2.FILLED)
                gf,ga=rows[idx]["state"]["score"]
                write_text(im,f"{clock(i)}    INK {gf} - {ga} CPU",pos+104,96,.47)
                n=(1,2)[j]
                if i<t:label="#5 has the ball"
                elif i<t+6:label=f"#5 sets up the short pass toward #{n}"
                elif i<receipt:label="The ball is on its way"
                elif i<receipt+8:label=f"#{n} controls the pass"
                elif i<end:label="Inkling chooses the subsequent actions"
                else:label=("No goal in the next 30 seconds","Inkling scores 9.2 seconds after choosing the pass")[j]
                write_text(im,label,pos,463,.61)
            copies=15 if i in (t,end) else 2
            stream.write(im.tobytes()*copies);count+=copies
    assert enc.returncode==0
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=codec_name,nb_read_frames,width,height","-of","json",str(temp)]))["streams"][0]
    assert (info["codec_name"],int(info["nb_read_frames"]),info["width"],info["height"])==("h264",count,1304,480)
    temp.replace(dest)
    print(dest,count,flush=True)


if __name__=="__main__":
    render()
