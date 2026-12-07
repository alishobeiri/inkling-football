"""Show the ground-pass replay at full resolution and identify the three involved shirts."""
import json
import subprocess
import cv2
import numpy as np

from render_ground_outlet_shape import START,END,PATH,OUT,SEED
from render_lead_pass_choice import track
from render_conceded_reels import clock,write_text
from shot_preparation import metres


def marker(image,point,label,offset,color):
    x,y=point
    px,py=x+offset[0],y+offset[1]
    cv2.ellipse(image,(x,y),(13,5),0,0,360,color,2,cv2.LINE_AA)
    w=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.58,1)[0][0]+18
    cv2.line(image,(x+5,y-6),(px+8,py+4),color,1,cv2.LINE_AA)
    cv2.rectangle(image,(px,py-20),(px+w,py+5),(30,35,28),cv2.FILLED)
    cv2.putText(image,label,(px+8,py),cv2.FONT_HERSHEY_SIMPLEX,.58,color,1,cv2.LINE_AA)


def main():
    data=json.loads((OUT/"defensive-outlet-camera-trace.json").read_text())["ground"]
    frames=track(PATH.parents[2],dict(seed=SEED),"usual",START,END,data["rows"],size=(960,540))
    freeze=data["kick"]+1
    s=next(r["state"] for r in data["rows"] if r["frame"]==freeze)
    # Identify the two off-ball shirts independently from four other yellow shirts
    # in this exact camera frame, then anchor the markers at their visible boots.
    anchors={0:(149,147),1:(661,23),2:(524,333),3:(716,188),7:(699,252)}
    matrix,_=cv2.findHomography(np.float32([metres(s["ours"][n]) for n in anchors]),np.float32(list(anchors.values())))
    shirts=(6,4,5);feet=((284,214),(497,190),(673,98))
    predicted=cv2.perspectiveTransform(np.float32([[metres(s["ours"][n]) for n in shirts]]),matrix)[0]
    assert max(np.linalg.norm(predicted-np.float32(feet),axis=1))<25
    dest=OUT/"number-6-ground-pass.mp4";tmp=dest.with_suffix(".partial.mp4")
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","960x600","-r","20",
         "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    count=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
        for i,frame in enumerate(frames,START):
            im=np.full((600,960,3),(29,33,28),np.uint8);im[:540]=frame
            cv2.rectangle(im,(149,0),(462,37),(30,36,30),cv2.FILLED)
            write_text(im,f"{clock(i)}    INK 1 - 0 CPU",161,27,.68)
            if i==freeze:
                marker(im,feet[0],"#6  Passer",(-120,64),(252,242,206))
                marker(im,feet[1],"#4  Actual receiver",(25,69),(107,238,174))
                marker(im,feet[2],"#5  Prompt suggestion",(20,-49),(113,223,252))
                caption="The prompt suggested #5 through the middle. The kick went to #4."
                cv2.imwrite(str(OUT/"ground-pass-contact.png"),im[:540])
            elif i<518:caption="#6 is moving toward his own goal."
            elif i<=525:caption="Inkling tries the central pass suggested by the prompt."
            elif i<=531:caption="The ball travels to #4."
            elif i<=537:caption="#4 gets the first touch."
            elif i<=542:caption="Opponent #8 wins the ball."
            elif i<=551:caption="Opponent #8 shoots."
            else:caption="The keeper saves."
            write_text(im,caption,15,577,.70)
            copies=60 if i==freeze else 4
            pipe.write(im.tobytes()*copies);count+=copies
    assert enc.returncode==0
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
         "-show_entries","stream=nb_read_frames,width,height,codec_name,duration","-of","json",str(tmp)]))["streams"][0]
    assert (int(probe["nb_read_frames"]),probe["codec_name"],probe["width"],probe["height"])==(count,"h264",960,600)
    tmp.replace(dest);print(dest,probe,flush=True)


if __name__=="__main__":main()
