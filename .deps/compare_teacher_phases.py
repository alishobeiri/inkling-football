"""Isolate whether the reference prevents goals through its attacking or defending possessions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from compare_defensive_teacher import BASE,SEEDS,characterize
from evaluate_tamakeri import SOURCE as TEACHER
from match_analysis import score_totals
from match_store import save
from player_context import ACTION_KEYS,ACTIONS

OUT=ROOT/"runs/training-reference/tamakeri-medium-comparison/by-possession"


def possession(raw,last,new_score):
    side=int(raw["ball_owned_team"])
    if side in (0,1):return side
    if int(raw["game_mode"])!=0 or new_score or last is None:
        b=raw["ball"][:2]
        scale=np.array([54.4,83.6])
        distances=[np.linalg.norm((raw[k][raw[k+"_active"].astype(bool)]-b)*scale,axis=1).min()
                   for k in ("left_team","right_team")]
        return int(np.argmin(distances))
    return last


def engine(seed,teacher_side):
    from concession_risk import messages
    from evaluate_inkling import SCENARIO,simulator_slot
    from football_loop import football,state
    from test_concession_briefings import briefing
    game,answers=briefing("players-top20");cfg=game["features"];h=[];phase=None;previous=None;rows=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for tick in range(3001):
                s=state(obs,12,cfg);game["decisions"]=h+[dict(state=s,frame=tick)]
                a,b=messages(game,len(h));normal=answers[a["content"]][b["content"]]
                phase=possession(obs,phase,s["score"]!=previous);previous=s["score"]
                print(json.dumps([phase,ACTION_KEYS.index(normal),obs],default=lambda value:value.tolist()),flush=True)
                line=sys.stdin.readline()
                if not line:return
                k=int(line);assert 0<=k<19 and (phase==teacher_side or ACTION_KEYS[k]==normal)
                h=(h+[dict(state=s,reply=ACTION_KEYS[k],frame=tick)])[-4:]
                rows.append(dict(frame=tick,state={n:s[n] for n in ("score","possession","active","mode","ball")},action=ACTIONS[k]))
                batch,_,done,_=env.step(k);obs=batch[0];assert done==(tick==3000)
            end=state(obs,1)
            metrics=characterize(dict(decisions=rows,frames=3001,final_state=end))
            print(json.dumps(dict(score=end["score"],play=metrics)),flush=True)
        finally:env.close()


def play(job):
    seed,side=job;folder=OUT/("teacher-attack" if side==0 else "teacher-defense")
    path=folder/f"seed-{seed}.json"
    if path.exists():return
    sys.path.insert(0,str(TEACHER))
    import torch
    from football_ikki import Environment
    torch.set_num_threads(1);ref=Environment(dict(limit_steps=3002));model=ref.net()(ref)
    model.load_state_dict(torch.load(TEACHER/"models/1679.pth",map_location="cpu",weights_only=True));model.eval()
    actions=[];phases=[];previous=0;reserved=None;result=None;ticks=[];logits=[];usual=[]
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",str(seed),str(side)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as native:
        try:
            with torch.inference_mode():
                for tick,line in enumerate(native.stdout):
                    packet=json.loads(line)
                    if isinstance(packet,dict):result=packet;break
                    phase,normal,obs=packet
                    ref.play_info([dict(observation=dict(controlled_players=1,players_raw=[obs]),action=[previous]),None])
                    if phase!=side:
                        k,reserved=normal,None
                    elif reserved is not None:
                        k,reserved=reserved,None
                    else:
                        z,_,_,_=model.inference(ref.observation(0),None);legal=ref.legal_actions(0)
                        joint=max(legal,key=lambda a:z[a]);k,reserved=ref.special_to_actions(joint)
                        native_logits=np.full(19,-1000.,dtype=np.float32)
                        for j in legal:
                            button,_=ref.special_to_actions(j)
                            native_logits[button]=max(native_logits[button],float(z[j]))
                        ticks.append(tick);logits.append(native_logits);usual.append(normal)
                    previous=int(k);actions.append(previous);phases.append(phase)
                    native.stdin.write(str(previous)+"\n");native.stdin.flush()
            if native.wait() or result is None or len(actions)!=3001:raise RuntimeError(f"Incomplete phase comparison {job}")
        finally:
            if native.poll() is None:native.terminate()
    tmp=path.with_suffix(".partial.npz");np.savez_compressed(tmp,ticks=ticks,logits=logits,usual=usual)
    tmp.replace(path.with_suffix(".npz"))
    save(path,dict(seed=seed,teacher_side=side,score=result["score"],play=result["play"],actions=actions,phases=phases))
    print(seed,side,result["score"],flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(int(sys.argv[2]),int(sys.argv[3]));sys.exit()
    for name in ("teacher-attack","teacher-defense"):(OUT/name).mkdir(exist_ok=True,parents=True)
    save(OUT/"design.json",dict(seeds=SEEDS,
        test="Same forty medium fixtures. Two offline hybrid policies use the teacher on our possession only or opponent possession only. Loose balls stay with the last side until a restart or score; when unowned at a restart use the nearest on-field team in metres. The other phase uses the frozen hosted Inkling reply. Each controls only one player. Hybrid results are never counted as Inkling qualifications."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for n in (20,40):
            list(pool.map(play,[(s,side) for s in SEEDS[(0 if n==20 else 20):n] for side in (0,1)]))
            scores={name:[json.loads((OUT/name/f"seed-{s}.json").read_text())["score"] for s in SEEDS[:n]]
                    for name in ("teacher-attack","teacher-defense")}
            scores["inkling"]=[json.loads((BASE/f"progress-{s}.json").read_text())["score"] for s in SEEDS[:n]]
            results={k:dict(**score_totals(v),scores=v) for k,v in scores.items()}
            save(OUT/f"paired-{n}.json",results)
            print(n,{k:(v["clean_wins"],v["goals_for"],v["goals_against"]) for k,v in results.items()},flush=True)
