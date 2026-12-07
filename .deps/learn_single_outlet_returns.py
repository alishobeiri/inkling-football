"""Estimate the change in full-time goal difference caused by accepting one outlet suggestion."""
from math import dist
from time import sleep
import numpy as np

from compare_clean_defenses import frozen_json
from finish_own_half_outlet_returns import OUT
from match_store import load_match, save
from passing_targets import held_key
from play_crowded_warning import read
from qualify_own_half_outlet_evidence import OUT as PASS
from short_pass_projection import UNIT
from shot_preparation import metres

TARGETS=('goals_for','goals_against','win','clean_win')


def metrics(score):
    gf,ga=score
    return np.array([gf,ga,int(gf>ga),int(gf>ga==0)],dtype=float)


def features(r,s):
    passes=('p','h','l')
    suggested=r['chosen']
    base=r['original']
    forward=UNIT.get(held_key(s),(0.,0.))[0]
    ball=metres(s['ball'])
    close=min(dist(ball,metres(p)) for p,on in zip(s['theirs'],s['theirs_active']) if on)
    return [1.,float(r['kind']=='pending'),float(suggested in passes)-float(base in passes),
            float(suggested=='h')-float(base=='h'),ball[0]/54.4,abs(ball[1])/23,forward,
            min(12,close)/12,r['tick']/3001,float(s['score'][0]>s['score'][1])]


def dataset(group):
    rows=[]
    for idx,seeds in enumerate(read(PASS/'design.json')[group],1):
        for seed in seeds:
            [r]=read(OUT/group/f'seed-{seed}.json')['records']
            a,b=metrics(r['accepted']),metrics(r['usual'])
            if r['tick'] is None:
                assert np.array_equal(a,b)
                rows.append((None,a,b,seed))
                continue
            g=load_match(PASS/f'{group}-{idx}'/'challenger'/f'match-{seed}.json')
            z=g['decisions'][r['tick']]
            assert z['reply']==r['chosen'] and z['hard_game_read']['original']==r['original']
            assert r['verified_native_states']==len(g['decisions'])-r['tick']
            rows.append((features(r,z['state']),a,b,seed))
    assert len(rows)==len({r[-1] for r in rows})==40
    return rows


def fit(x,y,n,penalty):
    a=x[:,:n]
    return np.linalg.solve(a.T@a + penalty*np.eye(n),a.T@y)


def choose_model(rows):
    changed=[r for r in rows if r[0] is not None]
    x=np.array([r[0] for r in changed])
    y=np.array([r[1]-r[2] for r in changed])
    assert len(y)>=2
    variants=[]
    for n in (1,2,len(x[0])):
        for penalty in (4.,16.,64.):
            a=x[:,:n]
            w=fit(x,y,n,penalty)
            # Exact held-one-fixture-out prediction for fixed-penalty least squares.
            h=np.diag(a@np.linalg.solve(a.T@a+penalty*np.eye(n),a.T))
            held=y+(a@w-y)/(1-h[:,None])
            error=(held[:,0]-held[:,1])-(y[:,0]-y[:,1])
            variants.append(dict(width=n,penalty=penalty,mae=float(abs(error).mean()),
                                 mse=float(np.square(error).mean())))
    selected=min(variants,key=lambda r:(r['mse'],r['width'],-r['penalty']))
    w=fit(x,y,selected['width'],selected['penalty'])
    return dict(weights=w.tolist(),selected=selected,grid=variants)


def assess(rows,model):
    w=np.array(model['weights'])
    gains=[]
    picked=[]
    alternatives=0
    observed=[]
    expected=[]
    for v,a,b,seed in rows:
        prediction=np.asarray(v[:len(w)])@w if v is not None else np.zeros(len(TARGETS))
        d=prediction[0]-prediction[1]
        choose=bool(v is not None and (d>0 or (d==0 and prediction[1]<0)))
        chosen=a if choose else b
        alternatives+=int(choose)
        gains.append(chosen-a)
        picked.append(chosen)
        if v is not None:
            observed.append((a-b)[0]-(a-b)[1])
            expected.append(d)
    observed,expected=np.array(observed),np.array(expected)
    def total(v):
        return dict(zip(TARGETS,map(int,np.sum(v,axis=0)),strict=True))
    gains=np.asarray(gains)
    gd=gains[:,0]-gains[:,1]
    rng=np.random.default_rng(90368)
    boot=gd[rng.integers(0,len(gd),(5000,len(gd)))].mean(axis=1)
    return dict(fixtures=len(rows),eligible=len(observed),accept_suggestion=alternatives,
        accepted_at_every_change=total([r[1] for r in rows]),usual_at_sampled_change=total([r[2] for r in rows]),
        model_at_sampled_change=total(picked),goal_difference_gain_per_game_vs_always_accept=float(gd.mean()),
        paired_95pct_vs_always_accept=np.quantile(boot,[.025,.975]).tolist(),
        goal_difference_mse=float(np.mean((expected-observed)**2)),zero_prediction_mse=float(np.mean(observed**2)))


def main():
    folder=OUT/'terminal-value'
    folder.mkdir(exist_ok=True)
    frozen_json(folder/'design.json',dict(targets=list(TARGETS),features=['intercept','kick pending','new pass','new lob',
        'field x','absolute field y','forward heading','nearest rival gap','elapsed match','leading'],
        method='Use the measured full-time outcome difference of accepting exactly one requested change. Fit only '
        'on the first forty, select ridge shrinkage and model width by leave-one-fixture-out squared error in goal '
        'difference, and freeze before inspecting the independent forty. Compare always accepting, the underlying '
        'button at that same choice, and the learned ordering. Include zero-effect games, record policy utility and '
        'paired interval on the independent fixtures. An ordering learned from the first forty is exploratory.'))
    summary={}
    for group in ('screen','confirmation'):
        p=OUT/'matched-returns.json'
        while not p.exists() or group not in read(p):
            sleep(10)
        rows=dataset(group)
        if group=='screen':
            model=choose_model(rows)
            frozen_json(folder/'model.json',model)
        summary[group]=assess(rows,model)
        save(folder/'results.json',summary)
        print(group,summary[group],flush=True)


if __name__=='__main__':
    main()
