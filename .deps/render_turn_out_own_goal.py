"""Show the original own goal and the hosted turn from the same native match position."""
import json
import subprocess
import cv2
import numpy as np
from match_store import save
from render_conceded_reels import clock,write_text
from render_lead_pass_choice import track
from test_own_goal_carry import OFFICIAL,OUT

def main():
    t=json.loads((OUT/"focal-video-trace.json").read_text())
    i=t["start"];start=i-10;end=t["arms"]["usual"][-1]["frame"]
    assert end==1379 and t["outcomes"]["usual"]["ga"]==1 and t["outcomes"]["turn"]["ga"]==0
    seed=1146300936
    modes=("usual","turn")
    shots={m:track(OFFICIAL.parents[1],dict(seed=seed),OFFICIAL.name,start,end,t["arms"][m]) for m in modes}
    dest=OUT/"same-run-two-first-touches.mp4";tmp=dest.with_suffix(".partial.mp4");n=0
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x484","-r","10",
         "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc,proc.stdin as pipe:
        for tick in range(start,end+1):
            img=np.full((484,1304,3),(28,36,30),np.uint8)
            write_text(img,"Running back across our goal",10,32,.86)
            write_text(img,"Medium 11v11  |  Same starting position",867,30,.60)
            for x,m in zip((8,656),modes):
                write_text(img,"Original decision" if m=="usual" else "Turn toward the touchline",x,66,.72)
                img[77:437,x:x+640]=shots[m][tick-start]
                score=(2,0) if tick<end or m=="turn" else (2,1)
                cv2.rectangle(img,(x+98,79),(x+307,102),(34,42,29),cv2.FILLED)
                write_text(img,f"{clock(tick)}  INK {score[0]} - {score[1]} CPU",x+104,96,.44)
                msg="Our #10 is running back." if tick<i else ("Own goal." if tick==end else
                     "Last touch by #10. The ball rolls toward goal." if tick>1363 else "#10 keeps the inward run.")
                if m=="turn" and tick>=i:
                    msg="#10 turns wide." if tick<i+11 else "Inkling prevents the own goal."
                write_text(img,msg,x,466,.61)
            repeat=13 if tick in (i,end) else 2
            pipe.write(img.tobytes()*repeat);n+=repeat
    assert proc.returncode==0
    s=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames,width,height,codec_name","-of","json",str(tmp)]))["streams"][0]
    assert int(s["nb_read_frames"])==n and s["codec_name"]=="h264"
    tmp.replace(dest)
    save(OUT/"video-verification.json",dict(seed=seed,start=start,choice=i,goal=end,stream=s))
    print(dest,n)

if __name__=="__main__":main()
