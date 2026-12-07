"""Render the first paired opening where the player-and-place descriptions change Inkling's choice."""
import json
from math import hypot
import subprocess

import cv2
import numpy as np

from compare_dribble_pursuit import ROOT
from compare_space_before_pass import OUT as BASE, source_paths
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from football_loop import state
from match_store import load_match
from shot_preparation import metres
from render_conceded_reels import clock, write_text
from render_lead_pass_choice import track


def main():
    modes = ("geometry","player_place")
    for p in sorted(source_paths(), key=lambda p:int(p.stem[6:])):
        filename = BASE / "receiver-place/branches" / p.name.replace("match-", "seed-")
        cases = json.loads(filename.read_text())["records"]
        if cases and len({cases[0]["arms"][m]["buttons"][0] for m in modes}) == 2:
            case = cases[0]
            break
    else:
        raise RuntimeError("Both contexts chose the same opening throughout.")
    render_pair(p,case,modes,("Distances and passing lane","+ Passer and receiver roles and locations"),
                ROOT / "runs/charts/pass-or-carry-by-receiver.mp4")


def render_pair(p,case,modes,titles,dest,headline="Pass or carry from the same position?",mark_decision=False,post_ticks=70,
                show_keeper=False,show_receiver=None,decision_label="FIRST TOUCH NOW",show_actor=False):
    g = load_match(p)
    scenario=json.loads((p.parent/"settings.json").read_text())["scenario"]
    level={"11_vs_11_stochastic":"Medium","11_vs_11_hard_stochastic":"Hard",
           "11_vs_11_easy_stochastic":"Easy"}[scenario]
    t = case["tick"]
    start,end = t-5,t+post_ticks
    tracks = []
    with simulator_slot():
        for m in modes:
            arm = case["arms"][m]
            env, keys, ids = setup(g,p)
            try:
                raw = env.reset()[0]
                for row in g["decisions"][:start]:
                    raw = env.step(ids[row["action"]])[0][0]
                rows = []
                for j in range(start,end+1):
                    s = state(raw,12,g["features"])
                    age = j-t
                    if age <= 0:
                        assert s == g["decisions"][j]["state"]
                    if str(age) in arm["checks"]:
                        assert state_hash(s) == arm["checks"][str(age)]
                    action = keys[arm["buttons"][age]] if age >= 0 else g["decisions"][j]["action"]
                    rows.append(dict(frame=j,state=s,action=action))
                    raw = env.step(ids[action])[0][0]
            finally:
                env.close()
            tracks.append((rows, track(None,None,None,start,end,rows,path=p)))
    tmp = dest.with_suffix(".partial.mp4")
    count = 0
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x506",
            "-r","15","-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE) as enc, enc.stdin as stream:
        for idx,j in enumerate(range(start,end+1)):
            im = np.full((506,1304,3),(33,39,31),np.uint8)
            write_text(im,headline,9,32,.86)
            write_text(im,f"{level} 11v11",1116,30,.6)
            for x,title,(rows,frames) in zip((8,656),titles,tracks,strict=True):
                s = rows[idx]["state"]
                write_text(im,title,x,65,.66)
                im[76:436,x:x+640] = frames[idx]
                cv2.rectangle(im,(x+98,77),(x+312,102),(33,39,31),cv2.FILLED)
                gf,ga=s["score"]
                write_text(im,f"{clock(j)}    INK {gf} - {ga} CPU",x+104,96,.47)
                opening = rows[t-start]["action"].replace("_"," ")
                caption = decision_label if mark_decision and j==t else "First button"
                if show_receiver is not None:
                    rx,ry=metres(s["theirs"][show_receiver])
                    options=[]
                    for k,on in enumerate(s["ours_active"]):
                        if k and on:
                            dx,dy=metres(s["ours"][k])
                            if (dx-rx)*(-54.4-rx)+(dy-ry)*(-ry)>=0:
                                options.append((hypot(dx-rx,dy-ry),k))
                    mark="No outfielder goal-side"
                    if options:
                        gap,k=min(options)
                        mark=f"Goal-side: our #{k}, {gap:.1f} m away"
                    write_text(im,f"Their #{show_receiver}    {mark}",x,463,.62)
                elif show_keeper:
                    depth=(s["ours"][0][0]+1)*54.4
                    position="off the line" if depth>=0 else "behind the line"
                    write_text(im,f"Keeper {abs(depth):.1f} m {position}    @ #{s['active']}",x,463,.63)
                elif show_actor:
                    button=rows[idx]["action"].replace("_"," ")
                    write_text(im,f"@ #{s['active']}    {button}",x,463,.65)
                else:
                    write_text(im,f"{caption}   {opening}",x,463,.63)
                if mark_decision and j==t:
                    cv2.rectangle(im,(x+1,77),(x+638,435),(35,202,245),3)
                side,n = s["possession"]
                owner = f"Our #{n} has the ball" if side==0 else f"Their #{n} has the ball" if side==1 else "Ball loose"
                if show_keeper and j>=t:
                    owner+=f"    First button: {opening}"
                write_text(im,owner,x,491,.57)
            copies = 14 if j in (t,end) else 2
            stream.write(im.tobytes()*copies)
            count += copies
    assert enc.returncode == 0
    meta = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=codec_name,width,height,nb_read_frames","-of","json",str(tmp)]))["streams"][0]
    assert (meta["codec_name"],meta["width"],meta["height"],int(meta["nb_read_frames"])) == ("h264",1304,506,count)
    tmp.replace(dest)
    print(case["seed"],t,dest,count,flush=True)


if __name__=="__main__":
    main()
