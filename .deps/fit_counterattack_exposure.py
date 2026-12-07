"""Learn concession severity from observed changes of possession, split by whole hard fixtures."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from compare_clean_defenses import frozen_json
from counterattack_exposure import cover,threat
from fit_crowded_regain_warning import fixtures
from fit_first_touch_danger import fit
from match_store import load_match,save
from play_crowded_warning import read
from shot_preparation import metres
from study_second_defender import files,LEDGER

OUT=LEDGER/'counterattack-cost-at-a-regain'


def trace(path):
    dest=OUT/'turnovers'/path.name
    if dest.exists():return read(dest)
    game=load_match(path)
    rows=game['decisions']+[dict(state=game['final_state'])]
    states=[r['state'] for r in rows]
    previous=None;result=[]
    for t,s in enumerate(states):
        side,shirt=s['possession']
        if s['mode']!='normal' or (t and s['score']!=states[t-1]['score']):
            previous=None
            continue
        if side<0:continue
        lost=previous==0 and side==1
        previous=side
        if not lost or t+150>=len(states):continue
        scored=False;box=False
        for q in states[t:t+151]:
            if q['score']!=s['score']:
                scored=q['score'][1]>s['score'][1]
                break
            if q['mode']!='normal' or q['possession'][0]==0:break
            x,y=metres(q['ball'])
            if q['possession'][0]==1 and x<-54.4+16.5 and abs(y)<20.16:
                box=True
        f=cover(s,metres(s['ball']))
        result.append(dict(tick=t,location=f['location'],geometry=f['geometry'],scored=int(scored),box=int(box or scored)))
    save(dest,result)
    return result


def train(data,geometry):
    def vector(r):return r['location']+(r['geometry'] if geometry else [])
    return dict(geometry=geometry,heads=[fit([(vector(r),r[k]) for r in data]) for k in ('scored','box')])


def assess(rows,model):
    predictions=np.array([threat(r,model) for r in rows])
    labels=np.array([[r['scored'],r['box']] for r in rows])
    by_risk=np.argsort(predictions[:,0])
    tiers=[]
    for group in np.array_split(by_risk,4):
        tiers.append(dict(n=len(group),goals=int(labels[group,0].sum()),box=int(labels[group,1].sum()),
                          expected_goals=round(float(predictions[group,0].sum()),2)))
    return dict(n=len(rows),goals=int(labels[:,0].sum()),box=int(labels[:,1].sum()),
                brier=((labels-predictions)**2).mean(axis=0).tolist(),tiers=tiers)


def main():
    (OUT/'turnovers').mkdir(parents=True,exist_ok=True)
    old=fixtures();current=files()
    cohorts=dict(train=old['train']+old['tune']+current['train'],tune=old['held'],
                 current_validation=current['validation'],current_confirmation=current['confirmation'])
    assert sum(map(len,cohorts.values()))==len({p.name for ps in cohorts.values() for p in ps})
    frozen_json(OUT/'design.json',dict(seeds={k:[int(p.stem[6:]) for p in ps] for k,ps in cohorts.items()},
        method='At actual first opposing control after an open-play turnover, measure an opponent goal or controlled penalty-area entry before the next home control, stoppage or fifteen seconds. Fit location-only and location plus covering-line logistic regressions on 200 disjoint hard fixtures. Select the covering model only with a lower Brier score for both goals and box entries on 80 tuning fixtures. Measure both on two distinct groups of 40 using the current profile. The pass display gives conditional consequences if the opponent controls a ball at the closest point of its route.'))
    with ProcessPoolExecutor(3) as pool:
        groups={k:[r for batch in pool.map(trace,ps) for r in batch] for k,ps in cohorts.items()}
    models={name:train(groups['train'],g) for name,g in [('location',False),('cover',True)]}
    scores={k:{n:assess(rs,m) for n,m in models.items()} for k,rs in groups.items()}
    tuned=scores['tune']
    selected='cover' if all(a<b for a,b in zip(tuned['cover']['brier'],tuned['location']['brier'])) else 'location'
    frozen_json(OUT/'model.json',models[selected])
    save(OUT/'calibration.json',dict(selected=selected,cohorts=scores))
    for k,v in scores.items():print(k,v['cover']['n'],v['cover']['goals'],v['cover']['brier'],v['location']['brier'],flush=True)
    print(selected,flush=True)


if __name__=='__main__':main()
