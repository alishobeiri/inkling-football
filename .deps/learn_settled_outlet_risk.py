"""Use separately verified hard fixtures to test risk and progress estimates for both buttons."""
from concurrent.futures import ProcessPoolExecutor
from math import log
from random import Random

import numpy as np

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from first_touch_danger import log_odds
from fit_first_touch_danger import fit
from match_store import load_match, save
from offside_attempt import initial_request
from outlet_security import SUPPORTED, TARGETS, features, outcomes
from pass_delivery_value import BUTTONS
from passing_targets import held_key
from play_crowded_warning import read
from qualify_coached_delivery import OUT as OLD
from qualify_own_half_outlet_evidence import OUT as PASS
from short_pass_projection import UNIT

OUT=PASS/'settled-turnovers-and-controlled-gains'


def extract(job):
    group,p=job
    dest=OUT/group/p.name
    if dest.is_file():
        return read(dest)
    game=load_match(p)
    rows=game['decisions']
    states=[r['state'] for r in rows]+[game['final_state']]
    rng=Random(483110+game['seed'])
    candidates=[[],[]]
    for t,r in enumerate(rows):
        s=r['state']
        if (t+70<len(states) and s['active'] and s['ball'][0]<0 and r['reply'] in SUPPORTED
                and held_key(s) in UNIT and initial_request(rows,t)):
            candidates[int(r['reply'] in BUTTONS)].append(t)
    sampled=[]
    for group_ticks in candidates:
        rng.shuffle(group_ticks)
        ticks=[]
        for t in group_ticks:
            if all(abs(old-t)>=10 for old in ticks):
                ticks.append(t)
            if len(ticks)==30:
                break
        sampled.extend(ticks)
    examples=[]
    for t in sorted(sampled):
        s=states[t]
        button=rows[t]['reply']
        if (parts:=features(s,button)) is None:
            continue
        examples.append(dict(seed=game['seed'],tick=t,button=button,base=parts[0],geometry=parts[1],
                             labels=outcomes(states[t+1:t+71],s)))
    save(dest,examples)
    return examples


def group_rows(study,stage,arm,name):
    plan=read(study/'design.json')[stage]
    (OUT/name).mkdir(exist_ok=True)
    jobs=[]
    for i,seeds in enumerate(plan,1):
        folder=study/f'{stage}-{i}'/arm
        wait(folder/'verified-decisions.json')
        assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
        jobs.extend((name,folder/f'match-{s}.json') for s in seeds)
    with ProcessPoolExecutor(2) as pool:
        return [r for batch in pool.map(extract,jobs) for r in batch]


def vector(row,geometry):
    return row['base']+row['geometry'] if geometry else row['base']


def train(rows,geometry):
    heads={}
    for label in TARGETS:
        data=[(vector(r,geometry),int(r['labels'][label])) for r in rows]
        positives=sum(y for _,y in data)
        if 0<positives<len(data):
            heads[label]=fit(data)
        else:
            width=len(data[0][0])
            heads[label]=dict(mean=[0]*width,scale=[1]*width,weights=[0]*width,
                              bias=log((.5+positives)/(.5+len(data)-positives)))
    return dict(geometry=geometry,heads=heads)


def assess(rows,model):
    report={}
    for name,group in [('all',rows),('pass',[r for r in rows if r['button'] in BUTTONS]),
                       ('carry',[r for r in rows if r['button'] not in BUTTONS])]:
        if not group:
            continue
        counts={k:sum(r['labels'][k] for r in group) for k in group[0]['labels']}
        scores={}
        for k,m in model['heads'].items():
            x=np.array([log_odds(vector(r,model['geometry']),m) for r in group])
            pred=1/(1+np.exp(-np.clip(x,-30,30)))
            actual=np.array([r['labels'][k] for r in group],float)
            order=np.argsort(pred,kind='stable')
            quartiles=np.array_split(order,4)
            scores[k]=dict(brier=float(np.mean((pred-actual)**2)),predicted=float(pred.mean()),
                observed=float(actual.mean()),observed_by_predicted_quartile=[float(actual[q].mean()) for q in quartiles])
        report[name]=dict(requests=len(group),counts=counts,outcomes=scores)
    return report


def main():
    OUT.mkdir(exist_ok=True)
    groups=[('train',OLD,'screen'),('tune',OLD,'confirmation'),('screen',PASS,'screen'),
            ('confirmation',PASS,'confirmation')]
    seeds={name:[seed for block in read(study/'design.json')[stage] for seed in block] for name,study,stage in groups}
    assert all(len(s)==40 for s in seeds.values()) and len(set.union(*(set(s) for s in seeds.values())))==160
    frozen_json(OUT/'design.json',dict(seeds=seeds,targets=list(TARGETS),method=(
        'Sample fresh own-half control by outfielders from verified matches. Limit each fixture to 30 pass and '
        '30 movement/idle/sprint choices and separate like choices by a simulated second. All labels use the actual '
        'reactive continuation. Within five seconds mark our 8 m progress after five consecutive ticks of team '
        'control and whether another single teammate controls the ball for five ticks. After the first opponent '
        'touch in our half, allow two seconds to establish five ticks of possession, enter our box or score, '
        'before we recover five consecutive ticks. Compare button-only probabilities with pre-action pitch '
        'position, pressure, projected receiver or carrying direction and available cover. Select by settled-loss '
        'Brier score on the second old forty. Evaluate both frozen heads on two untouched forties. Logged forecasts '
        'are associational and require a paired replay before use.')))
    result={}
    models=None
    for name,study,stage in groups:
        rows=group_rows(study,stage,'challenger',name)
        if name=='train':
            models={key:train(rows,geom) for key,geom in [('buttons',False),('pitch',True)]}
        result[name]={k:assess(rows,model) for k,model in models.items()}
        if name=='tune':
            best=min(models,key=lambda k:result[name][k]['all']['outcomes']['settled_home_loss']['brier'])
            frozen_json(OUT/'model.json',models[best])
            result['chosen']=best
        save(OUT/'results.json',result)
        print(name,{k:(v['all']['requests'],v['all']['outcomes']['settled_home_loss']['brier']) for k,v in result[name].items()},flush=True)


if __name__=='__main__':
    main()
