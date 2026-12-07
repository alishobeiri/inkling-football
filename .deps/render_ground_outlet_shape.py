"""Render the matched defensive passes, with the engine's body angle at contact."""
from math import acos,degrees
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import json
import subprocess
import sys

from build_referee_touch_observer import OUT as LIB
from finish_ground_outlet_matches import OUT,files,setup,state_hash
from match_store import load_match,save

SEED=17182
START,END=508,561
PATH=next(p for p in files("confirmation") if p.stem==f"match-{SEED}")
DEST=OUT/"defensive-outlet-replay.mp4"


def replay():
    lib=LIB.with_name("referee-body-observer")
    sys.path.insert(0,str(lib))
    import _gameplayfootball
    assert Path(_gameplayfootball.__file__).resolve()==lib/"_gameplayfootball.so"
    from football_loop import state
    from evaluate_inkling import simulator_slot
    game=load_match(PATH)
    saved=json.loads((OUT/f"confirmation/seed-{SEED}.json").read_text())["records"][0]
    api=ctypes.CDLL(_gameplayfootball.__file__)
    api.football_audit_open.argtypes=[ctypes.c_char_p]
    api.football_audit_step.argtypes=[ctypes.c_int]
    events={}
    with TemporaryDirectory() as tmp,simulator_slot():
        for name,buttons in (("usual",[r["reply"] for r in game["decisions"]]),("ground",saved["actions"])):
            env,keys,ids=setup(game,PATH)
            try:
                f=Path(tmp)/name;rows=[]
                raw=env.reset()[0]
                for i,k in enumerate(buttons):
                    if i==START:assert api.football_audit_open(bytes(f))==0
                    s=state(raw,12,game["features"])
                    if name=="ground" and str(i) in saved["hashes"]:
                        assert state_hash(s)==saved["hashes"][str(i)]
                    if i<=518 or name=="usual":assert s==game["decisions"][i]["state"]
                    if START<=i<=END:
                        rows.append(dict(frame=i,state=s,action=keys[k]))
                        api.football_audit_step(i)
                    if i==END+1:api.football_audit_open(None)
                    obs,_,done,_=env.step(ids[keys[k]])
                    raw=obs[0]
                assert done and list(raw["score"])==saved[name]
                ts=[x.split() for x in f.read_text().splitlines()]
                kick=next(x for x in ts if x[0]=="P" and x[3:5]==["0","6"] and int(x[1])>=518)
                angles={}
                for x in ts:
                    if x[0]=="B" and x[1:5]==kick[1:5]:
                        angles[x[5]]=round(degrees(acos(max(-1,min(1,float(x[6]))))),1)
                events[name]=dict(rows=rows,kick=int(kick[1]),initial=int(kick[6]),refined=int(kick[7]),
                                  selected=int(kick[8]),body_angles=angles)
            finally:env.close();api.football_audit_open(None)
    assert events["ground"]["selected"]==4 and events["ground"]["kick"]==525
    save(OUT/"defensive-outlet-camera-trace.json",events)
    print([(m,v["kick"],v["selected"],{j:v["body_angles"][j] for j in ("4","5")}) for m,v in events.items()])


def render():
    import cv2
    import numpy as np
    from render_lead_pass_choice import track
    from render_conceded_reels import clock,write_text
    data=json.loads((OUT/"defensive-outlet-camera-trace.json").read_text())
    arms=("usual","ground")
    frames={m:track(PATH.parents[2],dict(seed=SEED),"usual",START,END,data[m]["rows"]) for m in arms}
    tmp=DEST.with_suffix(".partial.mp4")
    command=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x522","-r","20",
             "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    count=0
    with subprocess.Popen(command,stdin=subprocess.PIPE) as enc,enc.stdin as pipe:
        for tick in range(START,END+1):
            im=np.full((522,1304,3),(31,34,29),np.uint8)
            write_text(im,"Playing out from the back",12,33,.91)
            write_text(im,"Medium 11v11  |  Half speed",960,32,.66)
            for col,m in zip((8,656),arms):
                write_text(im,"Original lob" if m=="usual" else "Ground outlet suggested to #5",col,68,.74)
                im[80:440,col:col+640]=frames[m][tick-START]
                cv2.rectangle(im,(col+98,81),(col+301,104),(33,40,31),cv2.FILLED)
                write_text(im,f"{clock(tick)}   INK 1 - 0 CPU",col+103,99,.48)
                if m=="usual":
                    desc=("Same starting position." if tick<518 else "#6 requests the lob." if tick<530
                          else "#6 plays the lob upfield." if tick<559 else "#9 gains possession.")
                    sub=""
                else:
                    desc=("Same starting position." if tick<518 else "#6 turns diagonally toward #5." if tick==518
                          else "#6 requests the short pass." if tick<=525 else "#6 kicks toward #4." if tick<=531
                          else "#4 gets the first touch." if tick<538 else "Opponent #8 wins the ball." if tick<=542
                          else "Opponent #8 shoots." if tick<=551 else "Inkling's keeper gets a touch.")
                    a=data[m]["body_angles"]
                    sub=(f"Angle from #6's facing at contact    #4  {a['4']:.0f} deg    |    #5  {a['5']:.0f} deg"
                         if 526<=tick<=537 else "")
                write_text(im,desc,col+2,471,.67)
                if sub:write_text(im,sub,col+2,501,.53)
            repeats=24 if tick in (518,526,532) else 4
            pipe.write(im.tobytes()*repeats);count+=repeats
    assert enc.returncode==0
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
            "-show_entries","stream=nb_read_frames,width,height,codec_name,duration","-of","json",str(tmp)]))["streams"][0]
    assert int(probe["nb_read_frames"])==count and probe["codec_name"]=="h264" and (probe["width"],probe["height"])==(1304,522)
    tmp.replace(DEST)
    print(DEST,probe,flush=True)


if __name__=="__main__":
    replay() if sys.argv[1]=="trace" else render()
