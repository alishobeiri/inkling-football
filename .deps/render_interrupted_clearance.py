"""Show the verified cross to the keeper and the alternative goalkeeper clearance."""
import json
import subprocess
import cv2
import numpy as np
from render_conceded_reels import clock,write_text
from render_lead_pass_choice import track
from test_interrupted_pass_aim import OUT
from trace_native_concessions import OFFICIAL


def main():
    v=json.loads((OUT/"verified-focal-touches.json").read_text())
    t=json.loads((OUT/"focal-video-trace.json").read_text())
    seed=1291233906;start=1154;end=1197;arms=t["arms"]
    assert v["usual"]["kicks_by_7"][0]["target"]==0 and not v["wide"]["kicks_by_7"]
    assert any(e["tick"]==1181 and e["side"]==0 and e["shirt"]==0 and e["action"]=="long pass" for e in v["wide"]["touches"])
    tracks={m:track(OFFICIAL.parents[1],dict(seed=seed),OFFICIAL.name,start,end,seq) for m,seq in arms.items()}
    dest=OUT/"interrupted-pass-across-goal.mp4";tmp=dest.with_suffix(".partial.mp4");n=0
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x484","-r","10","-i","pipe:0",
         "-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for tick in range(start,end+1):
            img=np.full((484,1304,3),(28,36,30),np.uint8)
            write_text(img,"Defending a loose ball near our byline",10,32,.83)
            write_text(img,"Medium 11v11  |  Half speed",958,31,.61)
            for x,m in zip((8,656),("usual","wide")):
                write_text(img,"Track the ball inward" if m=="usual" else "Aim up the touchline",x,66,.71)
                img[77:437,x:x+640]=tracks[m][tick-start]
                cv2.rectangle(img,(x+98,79),(x+307,102),(34,42,29),cv2.FILLED)
                write_text(img,f"{clock(tick)}  INK 2 - {int(m=='usual' and tick==end)} CPU",x+104,96,.44)
                if tick<1157:msg="Both teams start here."
                elif tick<=1160:msg="#7 requests a long pass."
                elif tick<t["start"]:msg="The opponent makes contact."
                elif m=="usual":
                    msg=("#7 tracks the ball inward." if tick<1173 else "#7 kicks across goal toward our keeper."
                         if tick<1187 else "Opponent #2 reaches it first." if tick<1192 else "Opponent #2 shoots." if tick<end else "Goal conceded.")
                else:
                    msg=("#7 turns upfield." if tick<1173 else "The loose ball runs through." if tick<1181
                         else "Our keeper clears." if tick<1191 else "Our #2 collects the clearance.")
                write_text(img,msg,x,466,.59)
            copies=10 if tick==t["start"] else 15 if tick==end else 2
            sink.write(img.tobytes()*copies);n+=copies
    assert enc.returncode==0
    d=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=codec_name,nb_read_frames,width,height","-of","json",str(tmp)]))["streams"][0]
    assert d["codec_name"]=="h264" and int(d["nb_read_frames"])==n
    tmp.replace(dest);print(dest,n,flush=True)


if __name__=="__main__":main()
