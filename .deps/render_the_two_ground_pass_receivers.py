"""Show two verified live continuations from the same ground free kick, with the actual receivers."""
import json
from pathlib import Path
import subprocess

import numpy as np

from compare_challenge_followthrough import controls
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from football_loop import state
from hard_evals import check,read,verified_game
from play_defensive_context_through_full_time import study
from render_conceded_reels import write_text
from render_lead_pass_choice import track
from replay_box_entry_choices import fixtures
from test_the_named_receiver_in_full_matches import NAME


def main():
    # The first completed fixture with a verified change of aim and identifiable first control.
    seed=172116938
    p=next(p for p in fixtures()["public"] if p.stem==f"match-{seed}")
    base="responding-free-kicks"
    policies=(base,NAME)
    data=read(study(NAME)/"actual-receivers"/p.name)
    e=next(e for e in data["events"] if e["changed_inputs"] and e["actual"]["first_control"]==[0,e["support"]])
    g=verified_game(p.parent,seed)
    refs=[read(study(n)/n/f"seed-{seed}.json")["records"][0] for n in policies]
    tapes=[controls(r,"".join(row["reply"] for row in g["decisions"])) for r in refs]
    t=e["tick"]
    first=next(j for j,(a,b) in enumerate(zip(*tapes,strict=True)) if a!=b)
    check(first==t+1 and all(tape[t]=="p" for tape in tapes),"First change was not the aim of the same short pass")
    start,end=t-8,t+120
    panels=[]
    with simulator_slot():
        for tape in tapes:
            env,keys,ids=setup(g,p)
            try:
                raw=env.reset()[0]
                rows=[]
                for j,k in enumerate(tape[:end+1]):
                    s=state(raw,g["view"],g["features"])
                    rows.append(dict(frame=j,state=s,action=keys[k]))
                    raw=env.step(ids[keys[k]])[0][0]
            finally:
                env.close()
            first_control=next((j,row["state"]["possession"]) for j,row in enumerate(rows[t+1:],t+1)
                               if row["state"]["mode"]=="normal" and row["state"]["possession"][0]>=0
                               and row["state"]["possession"]!=[0,e["actual"]["taker"]])
            panels.append(dict(rows=rows,receipt=first_control,clip=track(None,None,None,start,end,rows,path=p)))
    check(panels[0]["receipt"][1]==[0,e["forward"]] and panels[1]["receipt"][1]==[0,e["support"]],
          "Rendered receivers do not match the coaching example")
    check(panels[0]["rows"][first]["state"]==panels[1]["rows"][first]["state"],"Different starting position")
    dest=study(NAME)/"two-ground-pass-receivers.mp4"
    tmp=dest.with_suffix(".partial.mp4")
    args=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x474","-r","10",
          "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p",
          "-movflags","+faststart",str(tmp)]
    count=0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as enc, enc.stdin as sink:
        for j in range(start,end+1):
            canvas=np.full((474,1304,3),(32,36,29),np.uint8)
            write_text(canvas,"Who should receive this free kick?",9,29,.86)
            write_text(canvas,"Hard 11v11   |   Both continuations played by Inkling",657,29,.60)
            for x,arm,title in zip((8,656),panels,(f'Usual aim toward #{e["forward"]}',f'Changed aim toward #{e["support"]}'),strict=True):
                write_text(canvas,title,x,61,.75)
                canvas[70:390,x:x+640]=arm["clip"][j-start][30:350]
                s=arm["rows"][j]["state"]
                possession,shirt=s["possession"]
                carrier="Ball in flight" if possession==-1 else ("Our" if possession==0 else "Their")+f" #{shirt} controls"
                if j==arm["receipt"][0]:
                    carrier=f"First control by our #{shirt}"
                write_text(canvas,f'{carrier}   |   Score {s["score"][0]} - {s["score"][1]}',x,424,.68)
                stage="Ground pass requested" if j==t else "Direction chosen" if j==first else f'{(j-t)/10:+.1f} s from pass request'
                write_text(canvas,stage,x,457,.60)
            copies=9 if j in (t,first,*(a["receipt"][0] for a in panels)) else 1
            sink.write(canvas.tobytes()*copies)
            count+=copies
    check(enc.returncode==0,"Could not encode the receiver comparison")
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=codec_name,width,height,nb_read_frames","-of","json",str(tmp)]))["streams"][0]
    check((stream["codec_name"],stream["width"],stream["height"],int(stream["nb_read_frames"]))==
          ("h264",1304,474,count),"Incomplete receiver comparison")
    tmp.replace(dest)
    print(dest,count,flush=True)


if __name__=="__main__":
    main()
