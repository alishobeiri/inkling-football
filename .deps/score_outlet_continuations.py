"""Test whether early positional values predict the later effect of one different outlet."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from evaluate_tamakeri import SOURCE
from finish_ground_outlet_matches import setup, state_hash
from finish_own_half_outlet_returns import OUT as TRIAL, PASS
from match_store import load_match, save
from play_crowded_warning import read
from player_context import ACTIONS
from qualify_inkling import ROOT, file_hash

OUT=TRIAL/'value-of-the-resulting-position'
AGES=(20,80)
ARMS=('accepted','usual')
_MODEL=None


def native(path,group):
    from football_loop import STICKY,state
    from phase_controls import native_controls,options
    g=load_match(path)
    r=read(TRIAL/group/path.name.replace('match-','seed-'))['records'][0]
    t=r['tick']
    rows=g['decisions']
    if t is None or t+min(AGES)>=len(rows):
        return
    assert r['verified_native_states']==len(rows)-t==len(r['usual_branch_buttons'])
    fs=g['features']
    sticky=native_controls(*options(fs))[2]
    idx=[sticky.index(k) for k in STICKY]
    def observation(raw,prior):
        obs=dict(raw,sticky_actions=[int(raw['sticky_actions'][j]) for j in idx])
        return obs,ACTIONS.index(prior) if prior in ACTIONS else -1
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for row in rows[:t]:
                raw=env.step(ids[row['action']])[0][0]
            assert state(raw,12,fs)==rows[t]['state']
            snap=env.get_state()
            for arm in ARMS:
                env.set_state(snap)
                hist=deque(maxlen=8)
                limit=len(rows)-t if arm=='usual' else min(max(AGES),len(rows)-t)
                chain=sha256()
                for age in range(1,limit+1):
                    k=rows[t+age-1]['reply'] if arm=='accepted' else r['usual_branch_buttons'][age-1]
                    raw=env.step(ids[keys[k]])[0][0]
                    if arm=='usual':
                        chain.update(bytes.fromhex(state_hash(state(raw,12,fs))))
                    if age<=max(AGES):
                        hist.append(observation(raw,keys[k]))
                    if age not in AGES or t+age>=len(rows):
                        continue
                    z=state(raw,12,fs)
                    if arm=='accepted':
                        assert z==rows[t+age]['state']
                    if str(age) in r['horizons']:
                        assert z['score']==r['horizons'][str(age)][arm]
                    x,y=z['ball'][:2]
                    side=z['possession'][0]
                    position=[x, (1 if side==0 else -1 if side==1 else 0), x*(1 if side==0 else 0),
                              x*(1 if side==1 else 0), abs(y)]
                    legal=len(hist)==8 and all(k>=0 for _,k in hist)
                    print(json.dumps(dict(age=age,arm=arm,score=z['score'],geometry=position,
                        fingerprint=state_hash(z),history=list(hist) if legal else None),
                        default=lambda v:v.tolist()),flush=True)
                if arm=='usual':
                    assert chain.hexdigest()==r['state_digest']
        finally:
            env.close()


def label(job):
    group,path=job
    dest=OUT/group/path.name.replace('match-','seed-')
    if dest.is_file():
        return
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(SOURCE))
    from football_ikki import Environment
    global _MODEL
    ref=Environment(dict(limit_steps=3002))
    if _MODEL is None:
        _MODEL=ref.net()(ref)
        _MODEL.load_state_dict(torch.load(SOURCE/'models/1679.pth',map_location='cpu',weights_only=True))
        _MODEL.eval()
    rows={}
    with subprocess.Popen([str(ROOT/'.football/bin/python'),__file__,'--engine',str(path),group],
                           text=True,stdout=subprocess.PIPE) as p:
        with torch.inference_mode():
            for line in p.stdout:
                z=json.loads(line)
                hist=z.pop('history')
                heads=None
                if hist:
                    ref.states=[]
                    for obs,prior in hist:
                        ref.play_info([dict(observation=dict(controlled_players=1,players_raw=[obs]),action=[prior]),None])
                    _,value,reward,_=_MODEL.inference(ref.observation(0),None)
                    heads=[float(np.asarray(x).item()) for x in (value,reward)]
                    assert np.isfinite(heads).all()
                rows.setdefault(str(z.pop('age')),{})[z.pop('arm')]=dict(**z,heads=heads)
        if p.wait():
            raise RuntimeError(path)
    assert all(set(a)==set(ARMS) for a in rows.values())
    save(dest,rows)


def gd(score):
    return score[0]-score[1]


def samples(group,age,horizon):
    out=[]
    for p in sorted((OUT/group).glob('seed-*.json')):
        r=read(TRIAL/group/p.name)['records'][0]
        data=read(p).get(str(age),{})
        if not data or any(data[k]['heads'] is None for k in ARMS):
            continue
        end=r if horizon=='full_time' else r['horizons'].get('300')
        if not end:
            continue
        a,b=(data[k] for k in ARMS)
        v=np.array(a['geometry']+a['heads'])-np.array(b['geometry']+b['heads'])
        out.append((r['seed'],v,gd(a['score'])-gd(b['score']),gd(end['accepted'])-gd(end['usual'])))
    return out


def assess(train,test):
    x=np.stack([r[1] for r in train]);z=np.stack([r[1] for r in test])
    y=np.array([r[3]-r[2] for r in train])
    score=np.array([r[2] for r in test]);target=np.array([r[3] for r in test])
    estimates={'zero':np.zeros(len(test)),'score_only':score}
    for name,dim in [('field_and_possession',5),('field_and_reference_value',7)]:
        scale=np.maximum(np.sqrt(np.mean(np.square(x[:,:dim]),axis=0)),.04)
        f=x[:,:dim]/scale
        w=np.linalg.solve(f.T@f+16*np.eye(dim),f.T@y)
        estimates[name]=score+(z[:,:dim]/scale)@w
    errors={name:np.square(v-target) for name,v in estimates.items()}
    diff=errors['field_and_possession']-errors['field_and_reference_value']
    rng=np.random.default_rng(42117)
    ci=np.quantile(rng.choice(diff,size=(4000,len(diff)),replace=True).mean(axis=1),[.025,.975])
    return dict(train=len(train),test=len(test),nonzero_terminal_or_30s=int(np.count_nonzero(target)),
        mse={k:float(v.mean()) for k,v in errors.items()},added_value_mse_gain_ci95=ci.tolist(),
        correct_direction_when_outcomes_differ={k:int(((np.sign(v)==np.sign(target))&(target!=0)).sum())
                                                 for k,v in estimates.items()})


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(PASS/'design.json')
    frozen_json(OUT/'design.json',dict(groups={k:groups[k] for k in ('screen','confirmation')},
        reference_sha256=file_hash(SOURCE/'models/1679.pth'),method=(
        'Assess one changed outlet on actual archived Inkling continuations. Recreate both native '
        'trajectories, read their positions after 2 s (primary) and 8 s (secondary), and compute '
        'the two frozen football reference value heads from eight raw observations and executed '
        'buttons. Skip an endpoint if a previous button is outside the reference vocabulary in '
        'either arm. Fit accepted-minus-usual paired, no-intercept ridge on the first '
        'forty, fixed penalty 16. On the independent forty compare predictions of the 30 s and '
        'full-time paired goal difference against zero, current score difference, and a geometric '
        'position/possession estimator. The post-action estimates are only offline training targets.')))
    paths=[]
    for group in ('screen','confirmation'):
        (OUT/group).mkdir(exist_ok=True)
        for i,seeds in enumerate(groups[group],1):
            folder=PASS/f'{group}-{i}'/'challenger'
            assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
            paths.extend((group,folder/f'match-{seed}.json') for seed in seeds)
    with ProcessPoolExecutor(2) as pool:
        for _ in pool.map(label,paths):
            pass
    summary={}
    for age in AGES:
        summary[str(age)]={h:assess(samples('screen',age,h),samples('confirmation',age,h)) for h in ('30s','full_time')}
    save(OUT/'held-out-values.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        native(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
