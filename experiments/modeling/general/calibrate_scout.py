"""Compare scout counterfactual choices to the original hosted policy on branch-validation seeds."""
import argparse,json,sqlite3,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from football_loop import football,state,INKLING
from decision_menu import report
from match_store import digest
from player_context import MENU_VIEW,KEY_TO_ACTION,ACTIONS,system_prompt
from scout_context import candidate_keys,fixed_features,action_features

p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("model",type=Path)
p.add_argument("--seeds",nargs="+",type=int,required=True);args=p.parse_args()
model=cv2.ml.RTrees_load(str(args.model))
root=ROOT/'runs/reliability';prompt=system_prompt(MENU_VIEW,'11_vs_11_stochastic',2,(root/'v03/tactics.txt').read_text().strip())
policy=digest(json.dumps([INKLING,"Inkling2 effort=0 greedy max_tokens=1 legal-v1",prompt]))
db=sqlite3.connect(f"file:{root/'v03/hosted-actions.sqlite'}?mode=ro",uri=True)
cache={s:json.loads(r)['key'] for s,r in db.execute('SELECT observation,result FROM decisions WHERE policy=?',(policy,))}
db.close()
all_rows=[]
for seed in args.seeds:
    data=np.load(args.data/f'seed-{seed}.npz');group=data['groups'];unique=set(group.tolist())
    e=football.create_environment(env_name='11_vs_11_stochastic',representation='raw',other_config_options={'game_engine_random_seed':seed,'episode_number':seed%2,'render_resolution_x':960,'render_resolution_y':540})
    try:
        ob=e.reset()[0];done=False;tick=0
        while not done and tick<=max(unique):
            s=state(ob,MENU_VIEW);txt=report(s);ks=candidate_keys(txt);selected=cache.get(txt,ks[0])
            if tick in unique:
                i=group==tick;f=fixed_features(s);X=np.asarray([action_features(f,k) for k in ks],dtype=np.float32)
                if X.shape==data['X'][i].shape and np.allclose(X,data['X'][i],atol=2.e-5):
                    v=data['y'][i];pred=model.predict(X)[1].ravel();baseline=ks.index(selected) if selected in ks else None
                    if baseline is not None:
                        alt=int(pred.argmax());all_rows.append((s['possession'][0],float(pred[alt]-pred[baseline]),float(v[alt]-v[baseline])))
            for j,k in enumerate([ACTIONS.index(KEY_TO_ACTION[selected]),0]):
                obs,_,done,_=e.step(k);ob=obs[0];tick+=1
                if done:break
    finally:e.close()
result={}
for phase,code in [('all',None),('defense',1),('attack',0),('loose',-1)]:
    result[phase]={}
    for th in (0,.03,.06,.09,.14):
        dif=[v for s,pred,v in all_rows if (code is None or s==code) and pred>th]
        if dif:result[phase][str(th)]={'n':len(dif),'mean_actual_gain':round(float(np.mean(dif)),4),'median':round(float(np.median(dif)),4)}
out=dict(compared=len(all_rows),thresholds=result)
args.model.with_suffix('.calibration.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
