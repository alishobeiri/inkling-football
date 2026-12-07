"""Show the two first actions after the same native defender switch."""
import json
import subprocess

import cv2
import numpy as np

from compare_box_receiver_handoffs import OUT, player, source_paths
from compare_dribble_pursuit import ROOT
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from football_loop import state
from match_store import load_match
from render_conceded_reels import clock, write_text
from render_lead_pass_choice import track


def render():
    # First pair in seed order with an observed change of shirt and a confirmed immediate press.
    for path in source_paths():
        replay=OUT/"replays"/path.name.replace("match-","seed-")
        if not replay.exists():
            continue
        cases=json.loads(replay.read_text())["records"]
        if cases and cases[0]["arms"]["pressure"]["buttons"][:2]=="wc":
            case=cases[0]
            break
    else:
        raise RuntimeError("No completed first-pressure replay")
    game=load_match(path)
    fs=json.loads((player("pressure")/"features.json").read_text())
    t=case["tick"]
    start,end=t-6,t+34
    modes=("switch","pressure")
    frames={}
    states={}
    with simulator_slot():
        for mode in modes:
            env,buttons,ids=setup(dict(game,features=fs),path)
            arm=case["arms"][mode]
            rows=[]
            try:
                obs=env.reset()[0]
                for row in game["decisions"][:start]:
                    obs=env.step(ids[row["action"]])[0][0]
                for j in range(start,end+1):
                    age=j-t
                    s=state(obs,12,fs)
                    if j<=t:
                        assert s==game["decisions"][j]["state"]
                    if str(age) in arm["checks"]:
                        assert state_hash(s)==arm["checks"][str(age)]
                    key=arm["buttons"][age] if age>=0 else game["decisions"][j]["reply"]
                    rows.append(dict(frame=j,state=s,action=buttons[key]))
                    obs=env.step(ids[buttons[key]])[0][0]
            finally:
                env.close()
            states[mode]=rows
            frames[mode]=track(None,None,None,start,end,rows,path=path,features=fs)
    a,b=states["switch"],states["pressure"]
    offset=t-start
    assert a[offset+1]["state"]==b[offset+1]["state"]
    assert a[offset]["state"]["active"]!=a[offset+1]["state"]["active"]
    assert b[offset+1]["action"]=="pressure" and "pressure" in b[offset+2]["state"]["sticky"]
    dest=ROOT/"runs/charts/first-action-after-box-switch.mp4"
    tmp=dest.with_suffix(".partial.mp4")
    count=0
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x510",
            "-r","20","-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE) as enc,enc.stdin as stream:
        for j in range(start,end+1):
            idx=j-start
            im=np.full((510,1304,3),(34,39,30),np.uint8)
            write_text(im,"What happens after the same defender switch?",9,32,.88)
            write_text(im,"Medium 11v11",1114,30,.62)
            for x,mode,title in zip((8,656),modes,("Switch only","Switch and offer pressure")):
                s=states[mode][idx]["state"]
                action=states[mode][idx]["action"].replace("_"," ")
                write_text(im,title,x,65,.68)
                im[76:436,x:x+640]=frames[mode][idx]
                write_text(im,f"@ #{s['active']}     Input: {action}     {clock(j)}",x,464,.65)
                team,n=s["possession"]
                owner=f"Our #{n} has the ball" if team==0 else f"Their #{n} has the ball" if team==1 else "Ball loose"
                held="Pressure held" if "pressure" in s["sticky"] else "Pressure off"
                write_text(im,f"{owner}   |   {held}",x,490,.56)
            repeat=22 if j in (t,t+1,t+2) else 4
            stream.write(im.tobytes()*repeat)
            count+=repeat
    assert enc.returncode==0
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=codec_name,nb_read_frames","-of","json",str(tmp)]))["streams"][0]
    assert stream["codec_name"]=="h264" and int(stream["nb_read_frames"])==count
    tmp.replace(dest)
    print(dest,count)


if __name__=="__main__":
    render()
