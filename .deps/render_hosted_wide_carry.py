"""Render the fully model-chosen exit that widened the passing angle before delivery."""
import json
import subprocess
import cv2
import numpy as np
from compare_first_touch_exits import OUT as BRANCHES
from match_store import load_match
from phase_controls import keys_for,options
from render_conceded_reels import clock,write_text
from render_ground_outlet_shape import PATH,SEED
from render_lead_pass_choice import track
from test_carry_before_defensive_pass import OUT


def main():
    v=json.loads((OUT/"focal-video-trace.json").read_text());rows=v["arms"]["carry"]
    ref=next(r for r in json.loads((BRANCHES/"trial"/f"seed-{SEED}.json").read_text())["records"]
             if r["mode"]=="near_touchline_carry")
    keys=keys_for(*options(load_match(PATH)["features"]))
    assert [r["action"] for r in rows if "action" in r]==[keys[k] for k in ref["buttons"]]
    assert ref["shots"]==[dict(tick=636,team=0,shirt=9)] and ref["kicks"][0]["target"]==2
    begin,end=510,644;frames=track(PATH.parents[2],dict(seed=SEED),"usual",begin,end,rows,size=(960,540))
    dest=OUT/"inkling-carries-wide.mp4";tmp=dest.with_suffix(".partial.mp4");count=0
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","960x614","-r","20","-i","pipe:0",
         "-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
        for i,frame in enumerate(frames,begin):
            im=np.full((614,960,3),(29,34,30),np.uint8);im[:540]=frame
            cv2.rectangle(im,(149,0),(460,37),(30,35,29),cv2.FILLED)
            write_text(im,f"{clock(i)}    INK 1 - 0 CPU",161,27,.68)
            if i<518:caption="#6 receives inside his own penalty area."
            elif i<523:caption="#6 takes the ball toward the near touchline."
            elif i<532:caption="Now wider, #6 sets up a lofted outlet."
            elif i<542:caption="The outlet travels toward #2 on the same side."
            elif i<574:caption="#2 receives near the touchline."
            elif i<=636:caption="#9 takes over further upfield."
            else:caption="#9 shoots."
            write_text(im,caption,16,574,.78)
            write_text(im,"Hosted Inkling chose every button.",16,601,.49)
            n=4 if 516<=i<=542 else 2
            pipe.write(im.tobytes()*n);count+=n
    assert enc.returncode==0
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
         "-show_entries","stream=nb_read_frames,codec_name,duration","-of","json",str(tmp)]))["streams"][0]
    assert int(probe["nb_read_frames"])==count and probe["codec_name"]=="h264"
    tmp.replace(dest);print(dest,probe)


if __name__=="__main__":main()
