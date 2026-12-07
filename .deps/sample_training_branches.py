"""Offline tactical experiments. No simulated future or simulator checkpoint enters evaluation prompts."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import sqlite3
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from football_loop import football, state, INKLING
from decision_menu import report
from player_context import ACTIONS,KEY_TO_ACTION,MENU_VIEW,system_prompt
from match_store import digest
from scout_context import fixed_features,action_features,candidate_keys

def value(obs):
    x,y=map(float,obs['ball'][:2]);side=int(obs['ball_owned_team'])
    ownership=(1 if side==0 else -1 if side==1 else 0)
    danger=max(0,-x-.46)*(1.1-min(.7,abs(y)*1.6))
    chance=max(0,x-.46)*(1.1-min(.7,abs(y)*1.6))
    return .46*x+.18*ownership+1.0*(chance-danger)+4.0*(int(obs['score'][0])-int(obs['score'][1]))

def collect(job):
    seed,spacing,max_samples,folder=job
    folder=Path(folder)
    path=folder/f'seed-{seed}.npz'
    if path.exists():return seed,'cached'
    prompt=system_prompt(MENU_VIEW,'11_vs_11_stochastic',2,(ROOT/'runs/reliability/v03/tactics.txt').read_text().strip())
    policy=digest(json.dumps([INKLING,"Inkling2 effort=0 greedy max_tokens=1 legal-v1",prompt]))
    db=sqlite3.connect(f"file:{(ROOT/'runs/reliability/v03/hosted-actions.sqlite').resolve()}?mode=ro",uri=True)
    cache={s:json.loads(r)['key'] for s,r in db.execute('SELECT observation,result FROM decisions WHERE policy=?',(policy,))}
    db.close()
    env=football.create_environment(env_name='11_vs_11_stochastic',representation='raw',
                other_config_options={'game_engine_random_seed':seed,'episode_number':seed%2,'render_resolution_x':960,'render_resolution_y':540})
    action_ids={k:ACTIONS.index(a) for k,a in KEY_TO_ACTION.items()}
    samples=[];labels=[];groups=[];fallbacks=0
    def decide(obs):
        nonlocal fallbacks
        s=state(obs,MENU_VIEW);txt=report(s)
        ans=cache.get(txt)
        if ans is None:
            fallbacks+=1
            ans=candidate_keys(txt)[0]
        return ans
    def step(k):
        ob,_,done,_=env.step(action_ids[k])
        if not done:ob,_,done,_=env.step(0)
        return ob[0],done
    try:
        ob=env.reset()[0];done=False;tick=0;count=0
        while not done and count<max_samples:
            # Deterministic spacing uses only the training seed, with no selection on outcome.
            original=decide(ob)
            if tick%spacing == 2*(seed%(spacing//2)) and ob['game_mode']==0 and int(ob['steps_left'])>50:
                s=state(ob,MENU_VIEW);txt=report(s);keys=candidate_keys(txt)
                if len(keys)>=2:
                    snap=env.get_state()
                    f=fixed_features(s)
                    returns=[]
                    for key in keys:
                        env.set_state(snap)
                        nxt,fin=step(key)
                        estimates=[]
                        for j in range(15):
                            if fin:break
                            nxt,fin=step(decide(nxt))
                            if j in (3,8,14):estimates.append(value(nxt))
                        returns.append(float(np.mean(estimates)) if estimates else value(nxt))
                    env.set_state(snap)
                    avg=sum(returns)/len(returns)
                    for key,v in zip(keys,returns):
                        samples.append(action_features(f,key));labels.append(v-avg);groups.append(tick)
                    count+=1
            ob,done=step(original);tick+=2
        np.savez_compressed(path,X=np.asarray(samples,dtype=np.float32),y=np.asarray(labels,dtype=np.float32),
                            groups=np.asarray(groups,dtype=np.int32),fallbacks=np.array(fallbacks))
        return seed,(count,len(labels),fallbacks)
    finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--spacing',type=int,default=24);p.add_argument('--samples',type=int,default=130);p.add_argument('--jobs',type=int,default=5);p.add_argument('--folder',type=Path,required=True)
    args=p.parse_args();args.folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for f in as_completed([pool.submit(collect,(s,args.spacing,args.samples,args.folder)) for s in args.seeds]):print(f.result(),flush=True)
