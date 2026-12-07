"""Align two native replays at the decision half a second before a defender's touch."""
from pathlib import Path
import json
import sqlite3
import subprocess
import tempfile

import numpy as np
from branch_runner_or_carrier import CACHE, SCENARIO
from evaluate_inkling import simulator_slot
from football_loop import football, state
from match_store import load_match, write_match
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from render_restart_drop import GOLD, WHITE, text
from render_switch_pressure import capture
from replay_scoring_regains import LATEST, OUT
from sampling_protocol import policy_id

SEED, FIRST, FINISH = 1447297260, 1401, 1444


def fork_game(g, tmp):
    fs = g["features"]
    names,ids,_ = native_controls(*options(fs))
    keys = keys_for(*options(fs))
    model = (LATEST/"sampler-checkpoint.txt").read_text().strip()
    rows = g["decisions"]
    hist = rows[:FIRST].copy()
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
        game_engine_random_seed=SEED,episode_number=SEED%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
    try:
        obs=env.reset()[0]
        for r in hist:
            obs=env.step(ids[r["action"]])[0][0]
        for i in range(FIRST,FINISH):
            s = state(obs,12,fs)
            hist.append(dict(frame=i,state=s))
            if i==FIRST:
                assert s==rows[i]["state"]
                k="7"
            else:
                a,b=messages_at(dict(g,decisions=hist),i)
                hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                               (policy_id(model,a["content"]),b["content"])).fetchone()
                assert hit
                k=json.loads(hit[0])["key"]
            hist[-1].update(action=keys[k],reply=k)
            obs=env.step(ids[keys[k]])[0][0]
        final=state(obs,12,fs)
        assert rows[FINISH]["state"]["score"][1]==final["score"][1]+1
        write_match(tmp/f"match-{SEED}.json",dict(g,decisions=hist,final_state=final,
                    score=final["score"],finished=False,frames=len(hist)))
    finally:
        env.close()
        db.close()


if __name__=="__main__":
    game=load_match(LATEST/f"match-{SEED}.json")
    original=game["decisions"][FIRST]["state"]["score"]
    with tempfile.TemporaryDirectory(dir=OUT) as folder,simulator_slot(interactive=True):
        tmp=Path(folder)
        fork_game(game,tmp)
        clips=[capture(LATEST.name,FIRST,LATEST.parent,SEED,frames_after=FINISH-FIRST),
               capture(tmp.name,FIRST,tmp.parent,SEED,frames_after=FINISH-FIRST)]
        out=tmp/"recovery.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x500","-r","20",
             "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p",
             "-movflags","+faststart",str(out)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder, encoder.stdin as pipe:
            for j,pair in enumerate(zip(*clips)):
                h=j-4
                canvas=np.full((500,1240,3),(24,31,28),np.uint8)
                text(canvas,"Half a second before the ball reaches #3",14,36,.91,WHITE,2)
                text(canvas,f"Game time {h/10:+.1f} s",960,35,.68)
                for col,(s,k,pic) in enumerate(pair):
                    x=14+612*col
                    text(canvas,("Match replay","Same position, one changed button")[col],x,82,.77,GOLD,2)
                    canvas[98:393,x:x+600]=pic
                    if h<0:
                        line="Identical play before the decision"
                    elif h<5:
                        line=("Inkling ran right","Changed the input to up-left")[col]
                    elif col==0 and h==5:
                        line="Our #3 registers one touch"
                    elif s["score"][1]>original[1]:
                        line="Goal conceded"
                    else:
                        team,owner=s["possession"]
                        line=("Ball is loose" if team==-1 else ("Our" if team==0 else "Their")+f" #{owner} has the ball")
                    text(canvas,line,x,430,.70,WHITE,2)
                    text(canvas,f"Inkling {s['score'][0]} - {s['score'][1]} CPU       Controlled #{s['active']}",x,468,.61)
                repeat=20 if h in (0,5,13) else 3
                pipe.write(canvas.tobytes()*repeat)
        if encoder.returncode:
            raise RuntimeError("Encoding the native replay failed")
        out.replace(OUT/"half-second-before-the-touch.mp4")
