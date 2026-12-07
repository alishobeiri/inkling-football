"""Render both late goals in the newly qualified candidate's drawn match from the verified buttons."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import simulator_slot
from football_loop import football,state
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options

FOLDER=ROOT/"runs/staged-reliability/medium/20261202T074339299070Z"


def main():
    passing="--passing" in sys.argv
    folder=FOLDER.parent/"20261202T075929313817Z" if passing else FOLDER
    scores=json.loads((folder/"result.json").read_text())["scores"]
    frozen=json.loads((folder/"frozen.json").read_text())
    seed=1960298425 if passing else next(s for s,score in zip(frozen["seeds"],scores) if score==[1,1])
    g=load_match(folder/f"match-{seed}.json");rr=g["decisions"];fs=g["features"]
    ticks=[i for i in range(1,len(rr)) if rr[i]["state"]["score"]!=rr[i-1]["state"]["score"]]
    if passing:
        assert g["score"]==[6,0] and 1658 in ticks and rr[1658]["state"]["score"]==[4,0]
        assert [(rr[t]["reply"],rr[t]["state"]["possession"]) for t in (1570,1586,1645)]==[("h",[0,2]),("l",[0,8]),("s",[0,6])]
        assert rr[1609]["state"]["possession"]==[0,6] and all(r["state"]["possession"][0]!=1 for r in rr[1570:1658])
        start,stop,ticks=1555,1666,[1658]
    else:
        assert [rr[i]["state"]["score"] for i in ticks]==[[0,1],[1,1]]
        start=max(0,ticks[0]-122);stop=min(3000,ticks[-1]+10)
    opts=options(fs);name,idx,_=native_controls(*opts)
    keys={k:idx[a] for k,a in keys_for(*opts).items()};dest=folder/("passing-replay" if passing else "draw-replay");dest.mkdir(exist_ok=True)
    setup=dict(env_name=frozen["source_settings"]["scenario"],representation="raw",other_config_options=dict(
        game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
    with simulator_slot(interactive=True),tempfile.TemporaryDirectory(dir=dest) as tmp:
        env=football.create_environment(**setup);cam=None
        path=Path(tmp)/"goals.mp4"
        try:
            env.reset()
            cam=football.create_environment(**setup,render=True);cam.reset();frames=0
            with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x604",
                "-r","10","-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","fast","-crf","20",
                "-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE) as enc,enc.stdin as sink:
                for t,row in enumerate(rr[:stop+1]):
                    s=row["state"]
                    if start<=t:
                        assert state(env.unwrapped.observation()[0],12,fs)==s
                        if t==start:
                            cam.set_state(env.get_state());cam.disable_render();cam.render("rgb_array")
                        frame=cam.unwrapped.observation()[0]
                        if state(frame,12,fs)!=s:
                            cam.set_state(env.get_state());cam.disable_render();cam.render("rgb_array");frame=cam.unwrapped.observation()[0]
                        assert state(frame,12,fs)==s
                        im=np.zeros((604,960,3),np.uint8);im[:540]=frame["frame"]
                        minutes,seconds=divmod(round(t*1.8),60)
                        txt=f"{minutes:02d}:{seconds:02d}     Inkling  {s['score'][0]} - {s['score'][1]}  Medium CPU"
                        cv2.putText(im,txt,(20,566),cv2.FONT_HERSHEY_SIMPLEX,.69,(242,245,243),1,cv2.LINE_AA)
                        cv2.putText(im,f"Controlled #{s['active']}     {row['action'].replace('_',' ')}",(20,591),cv2.FONT_HERSHEY_SIMPLEX,.56,(191,212,224),1,cv2.LINE_AA)
                        sink.write(im.tobytes());frames+=1
                    env.step(keys[row["reply"]])
                    if t>=start:cam.step(keys[row["reply"]])
            if enc.returncode or frames!=stop-start+1:raise RuntimeError("Incomplete render")
            probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
                "stream=nb_frames,width,height,codec_name","-of","json",str(path)]))["streams"][0]
            assert int(probe["nb_frames"])==frames and probe["codec_name"]=="h264"
            path.replace(dest/("two-pass-goal.mp4" if passing else "late-equalizer.mp4"))
        finally:
            if cam:cam.close()
            env.close()
    save(dest/"replay.json",dict(seed=seed,goals=ticks,first_tick=start,last_tick=stop,rate=10,frames=frames,
        description="One continuous clip. Every displayed native observation matches the saved qualification trace, including the scoreboard and shirt under control."))
    print(seed,ticks,frames,flush=True)


if __name__=="__main__":main()
