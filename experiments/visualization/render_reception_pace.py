"""Show a regain helped by the pace choice and one where it lost possession."""
import json
import subprocess

import cv2
import numpy as np

from evaluate_inkling import simulator_slot
from match_store import load_match, save
from play_crowded_warning import read
from play_reception_pace import OUT
from render_conceded_reels import clock, write_text
from render_lead_pass_choice import track


def main():
    picks={}
    for pair in read(OUT/"screen.json")["pairs"]:
        case=pair["first"]
        if not case:continue
        loss=[case[k]["lost_at_home"] for k in ("current","pace")]
        if loss[0]==loss[1]:continue
        kind="keeps" if loss[0] else "loses"
        seed=pair["seed"]
        if kind not in picks or seed<picks[kind]["seed"]:
            picks[kind]=pair
    assert set(picks)=={"keeps","loses"}
    dest=OUT/"first-touch-replays.mp4";partial=dest.with_suffix(".partial.mp4");frames=0;examples=[]
    args=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x492","-r","10",
          "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p",
          "-movflags","+faststart",str(partial)]
    with simulator_slot(),subprocess.Popen(args,stdin=subprocess.PIPE) as proc,proc.stdin as sink:
        for kind in ("keeps","loses"):
            pair=picks[kind];i=pair["first"]["tick"];seed=pair["seed"];start=i-8;end=min(i+50,3000)
            paths=[next(OUT.glob(f"screen-*/{arm}/match-{seed}.json")) for arm in ("current","pace")]
            games=[load_match(p) for p in paths];steps=[g["decisions"] for g in games]
            assert steps[0][i]["state"]==steps[1][i]["state"] and steps[1][i]["reply"]=="R"
            tracks=[track(None,None,None,start,end,path=p) for p in paths]
            title="Easing off avoids an own-half turnover" if kind=="keeps" else "Easing off leads to an own-half turnover"
            for j in range(start,end+1):
                img=np.full((492,1304,3),(28,34,33),np.uint8)
                write_text(img,title,10,31,.79)
                write_text(img,"Hard 11v11    |    Half speed",998,30,.58)
                for arm,(x,caption) in enumerate(((8,"Current player"),(656,"With the pace choice"))):
                    row=steps[arm][j];s=row["state"]
                    write_text(img,caption,x,64,.72)
                    img[77:437,x:x+640]=tracks[arm][j-start]
                    cv2.rectangle(img,(x+97,78),(x+310,104),(31,39,31),cv2.FILLED)
                    write_text(img,f"{clock(j)}   INK {s['score'][0]} - {s['score'][1]} CPU",x+101,98,.45)
                    if j==i:cv2.rectangle(img,(x+1,78),(x+638,435),(35,201,244),3)
                    side,shirt=s["possession"]
                    owner="Loose ball" if side<0 else ("Our" if side==0 else "Their")+f" #{shirt} in possession"
                    button=row["action"].replace("_"," ")
                    write_text(img,f"{owner}    |    @ #{s['active']}   {button}",x,469,.55)
                copies=11 if j==i else 12 if j==end else 2
                sink.write(img.tobytes()*copies);frames+=copies
            examples.append(dict(seed=seed,tick=i,kind=kind,range=[start,end],paired_outcome=pair["first"]))
    assert proc.returncode==0
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=codec_name,width,height,nb_read_frames","-of","json",str(partial)]))["streams"][0]
    assert (probe["codec_name"],probe["width"],probe["height"],int(probe["nb_read_frames"]))==("h264",1304,492,frames)
    partial.replace(dest);save(OUT/"replay-examples.json",dict(video=dest.name,examples=examples,stream=probe))
    print(dest,frames,flush=True)


if __name__=="__main__":main()
