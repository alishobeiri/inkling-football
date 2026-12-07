"""Show the model's two real choices after a keeper's goal-line position is made explicit."""
import json
import subprocess
import cv2
import numpy as np
from match_store import load_match
from render_conceded_reels import clock,write_text
from render_ground_outlet_shape import PATH,SEED
from render_lead_pass_choice import track
from test_target_context_in_replay import OUT


def main():
    start=513;root=PATH.parents[2];tracks=[]
    g=load_match(PATH)
    assert g["decisions"][518]["state"]["score"]==[1,0]
    for arm in ("ranked","next"):
        v=json.loads((OUT/arm/"focal-video-trace.json").read_text());rs=v["arms"][arm]
        expected=v["outcomes"][arm]
        assert (expected["buttons"][:2],expected["first"][2],expected["ga"])==(
            (["7","p"],0,1) if arm=="ranked" else (["2","h"],9,0))
        end=554 if arm=="ranked" else 575
        images=track(root,{"seed":SEED},"usual",start,end,rs[:end-518+1])
        tracks.append(images)
    dest=OUT/"comparing-passing-targets.mp4";tmp=dest.with_suffix(".partial.mp4");count=0
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x516","-r","20","-i","pipe:0",
         "-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
        for t in range(start,576):
            im=np.full((516,1304,3),(27,34,28),np.uint8)
            write_text(im,"Choosing a pass from our penalty area",10,32,.82)
            write_text(im,"Same starting state  |  Hosted Inkling",859,30,.58)
            for x,title,frames in zip((8,656),("Receiver ranking","Ranking plus goal-line danger and onward support"),tracks):
                danger=x==656;idx=min(t-start,len(frames)-1);left=t>=554 and not danger
                write_text(im,title,x,64,.63);im[76:436,x:x+640]=frames[idx]
                cv2.rectangle(im,(x+98,78),(x+304,102),(32,38,30),cv2.FILLED)
                write_text(im,f"{clock(start+idx)}   INK 1 - {int(left)} CPU",x+103,95,.46)
                if t<518:line="#6 receives under pressure.";sub=""
                elif danger:
                    line=("Inkling aims wide toward #2." if t==518 else
                        "Inkling then requests a lob." if t<530 else "The ball travels upfield." if t<559
                        else "#9 receives in space." if t<=569 else "#9 shoots.")
                    sub="The context flags that an overhit keeper return points between our posts."
                else:
                    line=("Inkling aims back for a short pass." if t==518 else "#6 requests the ground pass." if t<525
                          else "The ball travels back to our keeper." if t<532 else "The keeper controls near our goal line." if t<540
                          else "Our keeper attempts a long ground pass." if t<=543 else "Their #7 shoots." if t<554
                          else "The opponent equalizes.")
                    sub="The goalkeeper was open and rated likelier to keep the first touch."
                write_text(im,line,x,465,.60);write_text(im,sub,x,495,.45)
            copies=23 if t in (518,532,554,559) else 3
            pipe.write(im.tobytes()*copies);count+=copies
    assert enc.returncode==0
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=codec_name,nb_read_frames","-of","json",str(tmp)]))["streams"][0]
    assert stream["codec_name"]=="h264" and int(stream["nb_read_frames"])==count
    tmp.replace(dest);print(dest,count,flush=True)


if __name__=="__main__":main()
