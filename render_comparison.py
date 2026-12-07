"""Draw two verified native replay branches side by side using their player and ball coordinates."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_store import load_match
from player_context import ACTIONS, KEY_TO_ACTION
from phase_controls import keys_for


def panel(obs, title, key, width=640):
    img = np.full((450, width, 3), (30, 34, 31), dtype=np.uint8)
    def label(text, pos, size=.62, color=(242, 245, 241)):
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    def xy(p):
        return round(320+283*p[0]), round(221+140*p[1]/.42)
    white = (200, 216, 200)
    for i in range(10):
        x = round(37+i*56.6)
        cv2.rectangle(img, (x,81), (round(37+(i+1)*56.6),361), (69+4*(i%2),103+5*(i%2),54), -1)
    cv2.rectangle(img,(37,81),(603,361),white,1)
    cv2.line(img,(320,81),(320,361),white,1)
    cv2.ellipse(img,(320,221),(48,37),0,0,360,white,1)
    for sign in (-1,1):
        gate=320+sign*283
        inner=gate-sign*80
        cv2.rectangle(img,(min(gate,inner),141),(max(gate,inner),301),white,1)
        cv2.rectangle(img,(min(gate,gate+sign*8),205),(max(gate,gate+sign*8),237),white,1)
    for team,color in (("right_team",(76,143,250)),("left_team",(247,148,72))):
        for idx,p in enumerate(obs[team]):
            if not obs[team+"_active"][idx]:
                continue
            point=xy(p)
            cv2.circle(img,point,7,(35,49,40),-1,cv2.LINE_AA)
            cv2.circle(img,point,5,color,-1,cv2.LINE_AA)
            if team=="left_team" and idx==obs["active"]:
                cv2.circle(img,point,10,(250,250,250),2,cv2.LINE_AA)
                label("@",(point[0]+8,point[1]-7),.45)
    ball=xy(obs["ball"])
    cv2.circle(img,ball,5,(25,42,32),-1,cv2.LINE_AA)
    cv2.circle(img,ball,3,(70,247,255),-1,cv2.LINE_AA)
    label(title,(32,32),.8)
    label(f"Inkling {obs['score'][0]} - {obs['score'][1]} CPU",(33,60))
    label(f"@  {key}   {keys_for(True,True,True)[key].replace('_',' ')}",(34,402),.70)
    label("Blue attacks right     Orange attacks left     Yellow ball",(35,431),.46)
    return img


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("branches",type=Path)
    p.add_argument("--frame",type=int,required=True)
    p.add_argument("--pairs",nargs=2,required=True)
    p.add_argument("--titles",nargs=2,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    game=load_match(args.trace)
    case=next(c for c in json.loads(args.branches.read_text()) if c["frame"]==args.frame)
    seed=game["seed"]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",
            other_config_options={"game_engine_random_seed":seed,"episode_number":seed%2,
                                  "render_resolution_x":960,"render_resolution_y":540})
        try:
            start=env.reset()[0]
            for row in game["decisions"]:
                if row["frame"]==args.frame:
                    assert state(start,game["view"],game["features"])==row["state"]
                    break
                env.step(ACTIONS.index(row["action"]))
                start=env.step(0)[0][0]
            checkpoint=env.get_state()
            panels=[]
            for name,title in zip(args.pairs,args.titles):
                branch=case["alternatives"][name]
                env.set_state(checkpoint)
                obs=start
                frames=[]
                for key in branch["keys"]:
                    for action in (ACTIONS.index(KEY_TO_ACTION[key]),0):
                        frames.append(panel(obs,title,key))
                        obs=env.step(action)[0][0]
                assert list(obs["score"])==branch["score"]
                frames += [panel(obs,title,key)]*12
                panels.append(frames)
        finally:
            env.close()
    assert len(panels[0])==len(panels[1])
    temp=args.output.with_suffix(".partial.mp4")
    with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1280x450",
                           "-r","10","-i","pipe:0","-an","-c:v","libx264","-crf","18","-pix_fmt","yuv420p",
                           "-movflags","+faststart",str(temp)],stdin=subprocess.PIPE) as enc:
        for left,right in zip(*panels):
            enc.stdin.write(np.concatenate((left,right),axis=1).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Video encoder failed")
    temp.replace(args.output)
    print(f"{len(panels[0])} frames; both native scores verified")


if __name__=="__main__":
    main()
