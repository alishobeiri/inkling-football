"""Show the onside short pass and its verified scoring sequence next to the original attack."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess

import cv2
import numpy as np
from match_store import save
from probe_moving_short_target import engine
from progressive_onside_outlet import keep_pass_aim
from render_conceded_reels import clock,write_text
from render_lead_pass_choice import track
from test_held_outlet_aim import OUT
from test_progressive_onside_outlet import first
from trace_native_concessions import source


def main():
    seed=17067
    case=next(r for r in json.loads((OUT/"test_new.json").read_text())["events"]
              if r["event"]["seed"]==seed and r["outcomes"]["keep"]["gf"]>r["outcomes"]["usual"]["gf"])
    event=case["event"];i=event["tick"];path=source("test_new")/f"match-{seed}.json"
    with TemporaryDirectory() as d:
        p=Path(d);(p/"focal").mkdir();save(p/"focal-positions.json",[event])
        engine(path,"focal",opening=first,follow=keep_pass_aim,output=p,variant="keep")
        trace=json.loads((p/"focal-video-trace.json").read_text())
    assert trace["outcomes"]==case["outcomes"]
    arms=trace["arms"];end=arms["keep"][-1]["frame"];begin=i-7
    assert arms["keep"][-1]["state"]["score"][0]==arms["keep"][0]["state"]["score"][0]+1
    frames={m:track(path.parents[2],event,"usual",begin,end,a) for m,a in arms.items()}
    scores={m:{r["frame"]:r["state"]["score"] for r in a} for m,a in arms.items()}
    dst=OUT/"onside-pass-to-number-2.mp4";tmp=dst.with_suffix(".partial.mp4");count=0
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x484","-r","10",
         "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as child, child.stdin as pipe:
        for tick in range(begin,end+1):
            img=np.full((484,1304,3),(28,36,30),np.uint8)
            write_text(img,"Two ways to play the same attack",10,32,.87)
            write_text(img,"Medium 11v11",1070,31,.61)
            for x,m in zip((8,656),("usual","keep")):
                title="Original long pass" if m=="usual" else "Short pass to the onside teammate"
                write_text(img,title,x,66,.70);img[77:437,x:x+640]=frames[m][tick-begin]
                a,b=scores[m].get(tick,arms[m][0]["state"]["score"])
                cv2.rectangle(img,(x+98,79),(x+307,102),(34,42,29),cv2.FILLED)
                write_text(img,f"{clock(tick)}  INK {a} - {b} CPU",x+104,96,.44)
                if tick<i:msg="Same starting position."
                elif m=="usual":
                    msg="Long pass." if tick<928 else "Opponent #3 intercepted." if tick<944 else ""
                else:
                    msg="Short pass toward #2." if tick<921 else "#2 receives onside." if tick<941 else "Inkling builds the attack."
                    if tick==end:msg="Goal for Inkling."
                if msg:write_text(img,msg,x,466,.63)
            copies=10 if tick==i else 16 if tick==end else 1
            pipe.write(img.tobytes()*copies);count+=copies
    assert child.returncode==0
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames,width,height,codec_name,duration","-of","json",str(tmp)]))["streams"][0]
    assert int(stream["nb_read_frames"])==count and stream["codec_name"]=="h264"
    tmp.replace(dst);save(OUT/"video-verification.json",dict(seed=seed,choice=i,goal=end,receiver=2,stream=stream))
    print(dst,stream,flush=True)


if __name__=="__main__":main()
