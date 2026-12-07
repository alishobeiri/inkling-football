"""Forecast who physically shoots next using only the current open-play Hard observation."""
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
from tempfile import NamedTemporaryFile
from pathlib import Path
import numpy as np

from compare_clean_defenses import frozen_json
from forecast_native_shots import fit,scores
from hard_evals import TRIALS,read
from learn_which_post_the_hard_striker_targets import paths
from match_store import load_match,save
from shot_preparation import metres

OUT=TRIALS/'near-term-shooter'
HORIZON=25
GOAL=(-54.4,0.)


def field(s):
    side,carrier=s['possession']
    if (s['mode']!='normal' or s['score'][1] or side!=1 or carrier<=0 or
            not -1.01<s['ball'][0]<.05 or s['ball'][2]>1.7):
        return {}
    b=metres(s['ball']);cp=metres(s['theirs'][carrier])
    defenders=[metres(p) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if j and on]
    offside=min(b[0],0.,sorted(metres(p)[0] for p,on in zip(s['ours'],s['ours_active']) if on)[1])
    cv=metres(s['theirs_direction'][carrier]);bv=metres(s['ball_direction'])
    result={}
    for j,(pos,on) in enumerate(zip(s['theirs'],s['theirs_active'])):
        if not j or not on:continue
        x,y=point=metres(pos);depth=x+54.4;length=dist(b,point)
        if j!=carrier and (depth>41 or abs(y)>26 or length>33 or x<offside-.25):continue
        target=dist(point,GOAL);vx,vy=metres(s['theirs_direction'][j])
        near=min(dist(p,point) for p in defenders)
        near_carrier=min(dist(p,cp) for p in defenders)
        ux,uy=(-54.4-x)/max(.1,target),-y/max(.1,target)
        lane=min((abs((px-x)*uy-(py-y)*ux) for px,py in defenders
                  if 0<(px-x)*ux+(py-y)*uy<target),default=15)
        tx,ty=(x-b[0])/max(1.,length),(y-b[1])/max(1.,length)
        passing=min((abs((px-b[0])*ty-(py-b[1])*tx) for px,py in defenders
                    if 0<(px-b[0])*tx+(py-b[1])*ty<length),default=12)
        goalie=metres(s['ours'][0])
        result[j]=[target,length,abs(y),depth,abs(target-17),b[0]+54.4,abs(b[1]),near,
                   near_carrier,min(lane,15),min(passing,12),vx,vy*(1 if y>=0 else -1),
                   vx*ux+vy*uy,cv[0],cv[0]*tx+cv[1]*ty,bv[0],hypot(*bv),goalie[0]+54.4,
                   abs(y-goalie[1]),min(15.,x-offside),float(s['theirs_roles'][j]==9)]
    return result


def extract(job):
    match,log=job
    game=load_match(match);data=read(log)
    assert game['seed']==data['seed'] and game['score']==data['score']
    rows=game['decisions']
    shots={}
    for e in data['touches']:
        if e['team']==1 and e['type']=='kicked' and e['action']=='shot' and 0<=e['tick']<len(rows):
            shots.setdefault(e['tick'],e['shirt'])
    out=[]
    for t in range(0,len(rows)-HORIZON,6):
        s=rows[t]['state'];features=field(s)
        if not features:continue
        label=-1;time=-1
        for i in range(t,t+HORIZON):
            z=rows[i]['state']
            if z['mode']!='normal' or z['score']!=s['score'] or z['possession'][0]==0:break
            if i in shots:
                label=shots[i];time=i-t;break
        for shirt,x in features.items():
            out.append(([game['seed'],t,shirt,s['possession'][1],label,time],x))
    return out


def dataset(name,files):
    dest=OUT/(name+'.npz')
    if not dest.is_file():
        with ProcessPoolExecutor(3) as pool:
            rows=[r for batch in pool.map(extract,files,chunksize=2) for r in batch]
        meta,x=zip(*rows,strict=True)
        with NamedTemporaryFile(dir=OUT,delete=False) as f:
            try:
                np.savez_compressed(f,meta=np.array(meta,dtype=np.int64),x=np.array(x,dtype=np.float32))
                f.close()
                Path(f.name).replace(dest)
            finally:
                Path(f.name).unlink(missing_ok=True)
    with np.load(dest) as data:return data['meta'],data['x']


def probability(x,model):
    return 1/(1+np.exp(-np.clip(scores(x,model),-30,30)))


def estimates(data,heads,columns):
    meta,x=data
    preds=np.empty(len(x));is_carrier=meta[:,2]==meta[:,3]
    for name,mask in [('carrier',is_carrier),('runner',~is_carrier)]:
        preds[mask]=probability(x[mask][:,columns],heads[name])
    states={}
    for (s,t,j,c,truth,dt),p in zip(meta,preds,strict=True):
        state=states.setdefault((s,t),dict(seed=int(s),tick=int(t),truth=int(truth),dt=int(dt),runner=-1,run_prob=0.,carrier=int(c)))
        if j==c:state['carrier_prob']=float(p)
        elif p>state['run_prob']:state.update(runner=int(j),run_prob=float(p))
    return list(states.values()),float(np.mean((preds[~is_carrier]-(meta[~is_carrier,2]==meta[~is_carrier,4]))**2))


def warnings(rows,cut,limit=None):
    selected=[];used={}
    for r in sorted(rows,key=lambda r:(-r['run_prob'],r['seed'],r['tick'])):
        if r['runner']<0 or r['run_prob']<cut or r['run_prob']<=r['carrier_prob']:continue
        ticks=used.setdefault(r['seed'],[])
        if any(abs(r['tick']-a)<HORIZON for a in ticks):continue
        ticks.append(r['tick']);selected.append(r)
        if limit and len(selected)>=limit:break
    return dict(alerts=len(selected),correct=sum(r['truth']==r['runner'] for r in selected),
                carrier_shot=sum(r['truth']==r['carrier'] for r in selected),
                distinct_matches=len(used),expected=sum(r['run_prob'] for r in selected),
                named_early_shots=sum(r['truth']==r['runner'] and r['dt']>=5 for r in selected))


def main():
    OUT.mkdir(exist_ok=True);groups=paths()
    sets={k:[int(p.stem[6:]) for p,_ in v] for k,v in groups.items()}
    assert len(set(s for g in sets.values() for s in g))==sum(map(len,sets.values()))
    frozen_json(OUT/'design.json',dict(groups=sets,horizon=HORIZON,method='Use native shot contacts (headers excluded), '
        'from complete verified Hard matches. Every sixth tick before conceding, forecast whether the same carrier '
        'or each onside candidate will shoot within 2.5 s before a stoppage or our next possession. Train separate '
        'ridge logistic heads on 219 matches. Compare with a model using just distance to goal and distance to '
        'ball. Choose the lowest probability among .04, .08, .12, .18, .24 which finds ten early named-runner '
        'shots on the 54 tuning fixtures with precision at least 15%. A warning requires the runner to be more '
        'likely than the carrier. Deduplicate overlapping warnings within each match. On each separate forty '
        'require >=8 early correctly named shots, better runner Brier error than geometry-only, and at least '
        'as many correct warnings at the same alert budget. No live confirmation seeds are used.'))
    train=dataset('train',groups['train']);meta,x=train
    role=meta[:,2]==meta[:,3]
    models={}
    columns={'field':list(range(x.shape[1])),'distances':[0,1]}
    for mode,cols in columns.items():
        models[mode]={name:fit(x[mask][:,cols],(meta[mask,2]==meta[mask,4]).astype(float))
                      for name,mask in [('carrier',role),('runner',~role)]}
    frozen_json(OUT/'models.json',models)
    tune=dataset('tune',groups['tune'])
    trained,_=estimates(tune,models['field'],columns['field'])
    calibration={str(k):warnings(trained,k) for k in (.04,.08,.12,.18,.24)}
    cut=next((float(k) for k,r in calibration.items() if r['named_early_shots']>=10 and r['correct']>=.15*r['alerts']),None)
    frozen_json(OUT/'threshold.json',dict(cut=cut,tuning=calibration))
    print('cut',cut,calibration,flush=True)
    if cut is None:
        save(OUT/'decision.json',dict(advance=False,reason='Insufficient off-ball shot signal on tuning matches.'));return
    results={}
    for name in ('screen','confirmation'):
        data=dataset(name,groups[name])
        field_states,field_brier=estimates(data,models['field'],columns['field'])
        simple_states,simple_brier=estimates(data,models['distances'],columns['distances'])
        a=warnings(field_states,cut);b=warnings(simple_states,0.,a['alerts'])
        passed=a['named_early_shots']>=8 and field_brier<simple_brier and a['alerts']==b['alerts'] and a['correct']>=b['correct']
        results[name]=dict(full=a,distances=b,full_brier=field_brier,distance_brier=simple_brier,passed=bool(passed))
        save(OUT/'results.json',results);print(name,results[name],flush=True)
    save(OUT/'decision.json',dict(advance=all(r['passed'] for r in results.values())))


if __name__=='__main__':
    main()
