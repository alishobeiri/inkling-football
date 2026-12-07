"""Forecast a dangerous opposing receiver while the passer still controls the ball."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

from compare_clean_defenses import frozen_json
from exposed_pass_receiver import HORIZON, actual, candidates, risk
from fit_first_touch_danger import fit
from fit_incoming_receiver import sources
from fit_opponent_receivers import OUT as PRIOR
from match_store import load_match, save
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT as NEW
from qualify_hard_demonstration_read import OUT as DEMO
from qualify_inkling import ROOT, file_hash
from qualify_own_half_outlet_evidence import OUT as PASS
from trace_when_the_carrier_passes_the_defender import OUT as TRACE

OUT=TRACE/'read-the-off-ball-run'


def spells(rows):
    spell=0
    last=None
    for r in rows:
        s=r['state']
        side,n=s['possession']
        if s['mode']!='normal' or side==0:
            last=None
        elif side==1 and n!=last:
            spell+=1
            last=n
        yield spell


def extract(job):
    name,path,prior=job
    dest=OUT/name/path.name.replace('match-','seed-')
    if dest.exists():
        return read(dest)
    g=load_match(path)
    assert g['finished'] and g['frames']==3001
    rows=g['decisions']
    found=[]
    for t,spell in enumerate(spells(rows)):
        if t+HORIZON>=len(rows) or rows[t]['state']['score'][1]:
            break
        if t%4:
            continue
        cs=candidates(rows[t]['state'],prior)
        if cs:
            n,age,exposed=actual(rows,t)
            found.append(dict(seed=g['seed'],tick=t,spell=spell,receiver=n,age=age,exposed=exposed,
                candidates=[dict(shirt=c['shirt'],base=c['base'],x=c['x']) for c in cs]))
    save(dest,found)
    return found


def predictions(records,model,key):
    result=[]
    for r in records:
        values=[risk(c,model) if key=='risk' else c['base'] for c in r['candidates']]
        best=int(np.argmax(values))
        result.append((r,values[best],r['candidates'][best]['shirt']))
    return result


def evaluate(predicted,cut):
    real={(r['seed'],r['tick']+r['age'],r['receiver']) for r,_,_ in predicted if r['exposed']}
    seen=set()
    correct=set()
    alarms=target_hits=0
    lead=[]
    for r,p,shirt in predicted:
        identity=r['seed'],r['spell']
        if p<cut or identity in seen:
            continue
        seen.add(identity)
        alarms+=1
        if shirt==r['receiver']:
            target_hits+=1
            if r['exposed']:
                correct.add((r['seed'],r['tick']+r['age'],shirt))
                lead.append(r['age']/10)
    hits=len(correct)
    precision=hits/max(1,alarms)
    recall=hits/max(1,len(real))
    return dict(alarms=alarms,correct_receiver=target_hits,dangerous_receptions=len(real),correct_danger=hits,
        precision=precision,recall=recall,f_half=1.25*precision*recall/max(1e-9,.25*precision+recall),
        median_lead_seconds=median(lead) if lead else None)


def main():
    OUT.mkdir(exist_ok=True)
    prior=dict(path=str((PRIOR/'receivers.npz').relative_to(ROOT)),sha256=file_hash(PRIOR/'receivers.npz'))
    groups=sources()
    for name,source,stage in [('current_first',DEMO,'screen'),('current_repeat',PASS,'confirmation'),
                              ('current_prospective',NEW,'screen')]:
        paths=[]
        for j,block in enumerate(read(source/'design.json')[stage],1):
            folder=source/f'{stage}-{j}'/'current'
            assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==block
            paths.extend(folder/f'match-{s}.json' for s in block)
        groups[name]=paths
    seeds=[p.name for ps in groups.values() for p in ps]
    assert len(seeds)==len(set(seeds))==440
    frozen_json(OUT/'design.json',dict(seeds={k:[p.name for p in ps] for k,ps in groups.items()},prior=prior,
        method='Sample every 0.4 seconds of a clean hard game while the opposing passer still controls the ball. '
        'Name the first different opponent to receive within 2.8 seconds, before a stoppage or our possession. '
        'Call the receipt dangerous if it is within 34 m of our goal line and 18 m of the centre with no '
        'outfielder within 4 m on the goal side. Fit a logistic estimate on 160 older hard fixtures; compare '
        'the existing next-receiver probability on identical candidates. Set each alert threshold on a '
        'separate eighty by unique-receipt F0.5, allowing at most one warning per passer possession. Evaluate '
        'both fixed alternatives on eighty more old fixtures and three distinct forties from the current player. '
        'Only the historical outcomes provide labels. No future positions, observed kick or eventual recipient '
        'are available when the model forecasts.'))
    report={}
    for name,paths in groups.items():
        (OUT/name).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            rows=[r for batch in pool.map(extract,[(name,p,prior) for p in paths]) for r in batch]
        if name=='train':
            xy=[(c['x'],int(r['exposed'] and r['receiver']==c['shirt'])) for r in rows for c in r['candidates']]
            model=fit(xy)
        if name=='train':
            report[name]=dict(fixtures=len(paths),positions=len(rows),candidate_examples=len(xy),
                              positive_examples=sum(y for _,y in xy))
        else:
            compare={}
            if name=='tune':
                cuts={}
            for key in ('prior','risk'):
                predicted=predictions(rows,model,key)
                if name=='tune':
                    grid=sorted(set(np.quantile([p for _,p,_ in predicted],np.linspace(.05,.995,31)).tolist()))
                    scores=[(evaluate(predicted,c),c) for c in grid]
                    cuts[key]=max(((v['f_half'],v['precision'],c) for v,c in scores if v['alarms']>=15))[-1]
                compare[key]=evaluate(predicted,cuts[key])
            report[name]=dict(fixtures=len(paths),positions=len(rows),**compare)
            if name=='tune':
                frozen_json(OUT/'model.json',dict(head=model,prior=prior,threshold=cuts['risk'],prior_threshold=cuts['prior']))
        save(OUT/'forecast-results.json',report)
        print(name,report[name],flush=True)


if __name__=='__main__':
    main()
