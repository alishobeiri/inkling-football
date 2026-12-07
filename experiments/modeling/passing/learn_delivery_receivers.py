"""Learn which teammate touches a delivered pass first from pre-kick geometry alone."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np

from compare_clean_defenses import frozen_json
from match_store import load_match,save
from measure_delivery_alternatives import OUT as PARENT,fixtures
from pass_delivery_value import BUTTONS
from play_crowded_warning import read
from pass_recipient_forecast import inputs

OUT=PARENT/'receiver-at-contact'


def data(job):
    stage,path=job;dest=OUT/stage/(path.stem+'.npz')
    if dest.exists():return
    rows=load_match(path)['decisions'];source=read(PARENT/stage/path.name);xs=[];mask=[];keys=[];labels=[];original=[]
    for r in source['records']:
        s=rows[r['tick']]['state']
        for k in BUTTONS:
            v,m=inputs(s,k);a=r['arms'][k];t=a['next_touch'];roles=[a['target'] if a['kicked'] else None,t[1] if t and t[0]==0 else None]
            ys=[who if who is not None and 0<=who<11 and m[who] else -1 for who in roles]
            xs.append(v);mask.append(m);keys.append(BUTTONS.index(k));labels.append(ys);original.append(np.argmin([z[0] if on else 99 for z,on in zip(v,m)]))
    np.savez_compressed(dest,x=np.asarray(xs),mask=np.asarray(mask),keys=np.asarray(keys),labels=np.asarray(labels),original=np.asarray(original))


def load(stage):
    files=[OUT/stage/(p.stem+'.npz') for p in fixtures()[stage]]
    chunks=[]
    for path in files:
        with np.load(path) as z:chunks.append(dict(z))
    return {k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]}


def probs(z,m,w):
    logits=np.where(m,z@w,-1e6);logits-=logits.max(1)[:,None];v=np.exp(logits);return v/v.sum(1)[:,None]


def fit(d,k,which,reg):
    mask=(d['keys']==k)&(d['labels'][:,which]>=0);x=d['x'][mask];m=d['mask'][mask];y=d['labels'][mask,which]
    mu=x[m].mean(0);scale=np.maximum(.1,x[m].std(0));z=np.clip((x-mu)/scale,-4,4);w=np.zeros(z.shape[-1]);I=reg*np.eye(len(w))
    ident=np.eye(11)[y]
    def loss(a):return -np.log(np.maximum(1e-10,probs(z,m,a)[np.arange(len(y)),y])).sum()+reg/2*(a@a)
    for _ in range(25):
        p=probs(z,m,w);delta=p-ident;grad=np.einsum('nj,njd->d',delta,z)+reg*w
        centered=z-np.einsum('nj,njd->nd',p,z)[:,None,:]
        h=np.einsum('nj,nja,njb->ab',p,centered,centered,optimize=True)+I
        step=np.linalg.solve(h,grad);rate=1;old=loss(w)
        while rate>1e-4 and loss(w-rate*step)>old:rate*=.5
        w-=rate*step
        if np.max(abs(rate*step))<1e-5:break
    return dict(mean=mu.tolist(),scale=scale.tolist(),weights=w.tolist())


def assess(d,heads,which):
    correct=base=top2=n=0;logloss=0.; confidence=0.;base2=0
    for k,h in enumerate(heads):
        keep=(d['labels'][:,which]>=0)&(d['keys']==k);x=d['x'][keep];m=d['mask'][keep];y=d['labels'][keep,which];indices=np.arange(len(y))
        z=np.clip((x-h['mean'])/h['scale'],-4,4);p=probs(z,m,h['weights']);order=np.argsort(-p,axis=1);n+=len(y)
        correct+=int((order[:,0]==y).sum());top2+=int((order[:,:2]==y[:,None]).any(1).sum());base+=int((d['original'][keep]==y).sum());base2+=int((np.argsort(np.where(m,x[:,:,0],99),axis=1)[:,:2]==y[:,None]).any(1).sum());logloss-=np.log(np.maximum(1e-10,p[indices,y])).sum();confidence+=p.max(1).sum()
    return dict(n=n,old=base,learned=correct,top_two=top2,old_top_two=base2,log_loss=float(logloss/n),mean_confidence=float(confidence/n))


def main():
    OUT.mkdir(exist_ok=True);fs=fixtures();frozen_json(OUT/'design.json',dict(method='Two conditional rankings. Train the first on the referee-recorded native target at kick contact, and the second on the first physically touching teammate after a confirmed pass. Use only available teammate positions and velocities, ball position, held direction and chosen button. Select regularization on twenty distinct fixtures. Test frozen ranks on two separate groups of forty. Report top one and top two, and their denominators.'))
    for k in fs:(OUT/k).mkdir(exist_ok=True)
    stages=('train','tune') if '--freeze' in sys.argv else tuple(fs)
    with ProcessPoolExecutor(3) as pool:list(pool.map(data,[(k,p) for k in stages for p in fs[k]]))
    d={k:load(k) for k in stages};heads={};results={}
    for which,name in enumerate(('target','teammate')):
        opts=[]
        for reg in (10,35,100):
            h=[fit(d['train'],k,which,reg) for k in range(3)];opts.append((assess(d['tune'],h,which)['log_loss'],reg,h))
        _,reg,h=min(opts);heads[name]=dict(l2=reg,heads=h);results[name]={stage:assess(z,h,which) for stage,z in d.items()}
    frozen_json(OUT/'model.json',heads)
    if '--freeze' not in sys.argv:frozen_json(OUT/'results.json',results)
    print(results,flush=True)

if __name__=='__main__':main()
