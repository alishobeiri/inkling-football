"""Forecast the heading at the actual kick and marginal offside risk using only pre-pass observations."""
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
from pathlib import Path
import json,sys
import numpy as np
from compare_clean_defenses import frozen_json
from compare_leading_offsides import OUT as PARENT
from fit_receiver_offside_risk import OUT as HIST
from match_store import load_match,save
from moving_offside import projection
from offside_attempt import initial_request,facts,log_odds
from onside_passing import margin,POWER
from passing_targets import held_key,receivers,receiver_on_heading
from tactical_context import KEYS,xy,lane_gap

OUT=PARENT/'kick-contact-direction'
M=54.4
FLIP={'6':'6','9':'3','8':'2','7':'1','4':'4','1':'7','2':'8','3':'9'}
def vector(rows,i,k):
    s=rows[i]['state'];n=s['active'];head=held_key(s);mirror=s['ball'][1]<0
    pitch=receivers(s,rows[i-1]['state'] if i else None)
    x,y=pitch[:2];v=xy(s['ours_direction'][n]);b=xy(s['ball']);bv=xy(s['ball_direction'])
    opponents=[xy(p) for p,on in zip(s['theirs'],s['theirs_active']) if on]
    pr=sorted(dist(pitch[:2],p)*M for p in opponents)
    prev=[held_key(r['state']) for r in rows[max(0,i-5):i] if r['state']['active']==n and r['state']['possession']==[0,n]]
    first=[int(k==j) for j in POWER]+[x*M,abs(y)*M,(b[0]-x)*M,(b[1]-y)*M*(-1 if mirror else 1),v[0]*M,v[1]*M*(-1 if mirror else 1),bv[0]*M,bv[1]*M*(-1 if mirror else 1),*pr[:2],int('sprint' in s['sticky']),len(prev),sum(z==head for z in prev)]
    items=[]
    for canonical in KEYS:
        h=FLIP[canonical] if mirror else canonical
        who,ax,ay=receiver_on_heading(*pitch,h,POWER[k])
        items.extend([int(h==head),int(bool(prev) and h==prev[-1]),min(30,dist((ax,ay),pitch[:2])*M),(ax-x)*M,(ay-y)*M*(-1 if mirror else 1),margin(s,who),projection(s,who,5),projection(s,who,10),min(dist(p,(ax,ay))*M for p in opponents),min(20,lane_gap(pitch[:2],(ax,ay),opponents)*M)])
    return first+items

def read(pair):
    path,ref=map(Path,pair);g=load_match(path);rs=g['decisions']+[dict(state=g['final_state'])]
    wh={x['decision'] for x in json.loads(ref.read_text())['offsides'] if x['awarded_to']==1}
    data=[];end=0
    for i,r in enumerate(rs[:-1]):
        s=r['state'];n=s['active'];k=r['reply'];head=held_key(s)
        if i<end or k not in POWER or not n or not head or not initial_request(rs,i):continue
        contact=None;flipped=s['ball'][1]<0;label=0;complete=0
        for j in range(i+1,min(len(rs),i+56)):
            z=rs[j]['state'];a=rs[j-1];side,shirt=z['possession'];end=j
            if contact is None and a['state']['possession']==[0,n] and side==-1 and a['state']['active']==n and j<=i+26:
                w=xy(z['ball_direction']);d=dist(w,xy(a['state']['ball_direction']))*M
                if hypot(*w)*M>.7 and d>.45:
                    # The native touch happens within this step after applying its action.
                    # A non-directional button normally leaves the current heading held.
                    contact=a.get('reply') if a.get('reply') in KEYS else held_key(a['state'])
            if j-1 in wh:label=1;break
            if z['mode']!='normal' or z['score']!=s['score'] or side==1:break
            if side==0 and shirt!=n:complete=1;break
            if rs[j].get('reply') in (*POWER,'s') and initial_request(rs,j):break
        h=KEYS.index(FLIP[contact] if flipped else contact) if contact in tuple(KEYS) else -1
        data.append((vector(rs,i,k),h,KEYS.index(FLIP[head] if flipped else head),label,complete,g['seed'],i))
    return data
def groups():
    archived=json.loads((HIST/'sample.json').read_text())['groups']
    ds={k:[pair for pair in v if '/medium/' in pair[0]] for k,v in archived.items()}
    for name in ('development','confirmation'):
        ds[name]=[(p,PARENT/name/'referee'/('medium-score-'+p.name)) for p in sorted((PARENT/name/'medium/score').glob('match-*.json'))]
    seeds=[Path(p).name for lst in ds.values() for p,ref in lst]
    assert len(seeds)==len(set(seeds)), 'A fixture appears in both training and assessment'
    return ds

def run():
    import torch
    from torch import nn
    from torch.nn import functional as F
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method="All eligible outfield open-play pass attempts with a visible heading in matched historical medium logs. Learn kick-time heading and the chance of a native attacking offside jointly, using mirrored position, current and recent aim, and the prospective receiver/line/space along each of the eight possible aim directions. Actual heading labels come only from detectable changes to a loose fast-moving ball. Historical seeds are disjoint across all stages. No result of a future tick enters the forecast. Select a warning threshold on older tuning seeds only. Before a live trial require better kick-heading accuracy than assuming the current aim stays held on older unseen and both recent sets, plus at least 5 correct warnings, 20% precision and 12% recall on the older unseen set and pooled recent sets."))
    arrays={}
    for name,ps in groups().items():
        file=OUT/(name+'.npz')
        if not file.exists():
            with ProcessPoolExecutor(max_workers=2) as pool:rs=[r for g in pool.map(read,ps) for r in g]
            x,h,old,y,complete,seeds,ticks=zip(*rs)
            np.savez_compressed(file,x=np.asarray(x,np.float32),heading=h,original=old,offside=y,completed=complete,seed=seeds,tick=ticks)
        with np.load(file) as f:arrays[name]=tuple(f[k] for k in ('x','heading','original','offside','completed'))
    torch.set_num_threads(2);torch.manual_seed(72108)
    x=arrays['train'][0];mean=x.mean(0);sd=x.std(0).clip(.05)
    to_tensor=lambda a:torch.tensor(a)
    data={k:(to_tensor(np.clip((t[0]-mean)/sd,-6,6)),to_tensor(t[1]),to_tensor(t[2]),to_tensor(t[3]).float(),to_tensor(t[4])) for k,t in arrays.items()}
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,48),nn.ReLU(),nn.Linear(48,16))
    def output(x):
        z=net(x);p=z[:,:8].softmax(dim=1)
        return z[:,:8],(p*z[:,8:].sigmoid()).sum(dim=1).clamp(.00001,.99999)
    def loss(x,h,y):
        logits,p=output(x);valid=h>=0
        return F.binary_cross_entropy(p,y)+.25*F.cross_entropy(logits[valid],h[valid])
    op=torch.optim.AdamW(net.parameters(),lr=.002);tr=data['train'];val=data['tune'];best=float('inf');saved=None
    for epoch in range(42):
        for ids in torch.randperm(len(tr[0])).split(160):
            op.zero_grad();step=loss(tr[0][ids],tr[1][ids],tr[3][ids]);step.backward();op.step()
        with torch.no_grad():score=float(loss(val[0],val[1],val[3]))
        if score<best:
            best=score;saved={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(saved)
    def stats(d,cut):
        x,h,old,y,completed=d;valid=h>=0
        with torch.no_grad():z,p=output(x)
        a=p>=cut;correct=int(y[a].sum());n=int(a.sum());total=int(y.sum())
        return dict(requests=len(y),detectable_kicks=int(valid.sum()),heading_correct=int((z.argmax(1)[valid]==h[valid]).sum()),held_correct=int((old[valid]==h[valid]).sum()),offsides=total,warnings=n,confirmed=correct,precision=correct/max(1,n),recall=correct/max(1,total),completions_warned=int(completed[a].sum()))
    grid=[(q,stats(val,q)) for q in (.08,.10,.12,.15,.18,.20,.22,.25,.28,.32,.38,.45)]
    good=[p for p in grid if p[1]['precision']>=.25 and p[1]['confirmed']>=5]
    cut=max(good,key=lambda a:(a[1]['recall'],a[1]['precision']))[0] if good else None
    report={} if cut is None else {k:stats(d,cut) for k,d in data.items()};passed=False
    if cut is not None:
        merged=tuple(torch.cat([u,v]) for u,v in zip(data['development'],data['confirmation']))
        report['recent_pooled']=stats(merged,cut)
        passed=all(report[n]['heading_correct']>report[n]['held_correct'] for n in ('test','development','confirmation')) and all(report[n]['confirmed']>=5 and report[n]['precision']>=.20 and report[n]['recall']>=.12 for n in ('test','recent_pooled'))
    if passed:
        np.savez_compressed(OUT/'model.npz',mean=mean,sd=sd,**{k:v.numpy() for k,v in saved.items()})
    save(OUT/'validation.json',dict(passed=passed,cut=cut,tuning=grid,results=report))
    print(passed,cut,{k:(v['heading_correct'],v['held_correct'],v['confirmed'],v['warnings'],v['offsides']) for k,v in report.items()},flush=True)
if __name__=='__main__':run()
