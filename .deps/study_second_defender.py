"""Trace contested recoveries and evaluate both covering roles on the selected hard player."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import LEDGER
from match_store import load_match,save
from play_crowded_warning import read
from qualify_inkling import file_hash
from second_defender import contest,offer,SYSTEM

BASE=LEDGER/'pass-delivery-before-release';OUT=LEDGER/'second-defender-at-the-challenge'


def files():
    profile=BASE/'full-hard-matches/player'; digest=file_hash(profile/'features.json')
    stages={'train':(BASE/'full-hard-matches','screen'),'validation':(BASE/'full-hard-matches','fresh'),
            'confirmation':(BASE/'independent-validation','third')};result={}
    for stage,(d,prefix) in stages.items():
        paths=sorted(d.glob(prefix+'-*/forecast/match-*.json'))
        assert len(paths)==40
        for folder in {p.parent for p in paths}:
            assert file_hash(folder/'features.json')==digest
            assert len([x for x in read(folder/'verified-decisions.json') if x['verified_decisions']==3001])==20
        result[stage]=paths
    assert len({p.name for ps in result.values() for p in ps})==120
    return result


def recovery(states,score,tag):
    first=None; secured=None; first_shirt=None; lost=None; streak=0;controlled_seconds=0
    for j,s in enumerate(states,1):
        if s['score']!=score or s['mode']!='normal':break
        side,shirt=s['possession']
        if side==0:
            if first is None:first=j;first_shirt=shirt
            streak+=1;controlled_seconds+=1
            if secured is None and (streak>=6 or shirt!=first_shirt):secured=j
        else:
            streak=0
            if side==1 and first is not None:lost=j;break
    return dict(regained=first is not None,secured=secured is not None,lost_unsettled=lost is not None and secured is None,
                first_shirt=first_shirt,by_support=first_shirt==tag['actor'],by_challenger=first_shirt==tag['challenger'],
                first_tick=first,secure_tick=secured,controlled_ticks=controlled_seconds)


def trace(path):
    g=load_match(path);rs=g['decisions'];last=-100;spells=[];regains=[]
    for i,r in enumerate(rs[:-80]):
        s=r['state'];side,n=s['possession']
        if i-last>=18 and (cue:=offer(rs,i,r['reply'],{})):
            tag=cue[1];out=recovery([v['state'] for v in rs[i+1:i+51]],s['score'],tag)
            spells.append(dict(tick=i,**tag,**out));last=i
        if i<1 or side!=0 or s['mode']!='normal' or s['ball'][0]>=0 or rs[i-1]['state']['possession'][0]==0:continue
        j=i-1
        while j>=max(0,i-35) and rs[j]['state']['possession'][0]==-1 and rs[j]['state']['mode']=='normal':j-=1
        if j<0 or i-j>35:continue
        z=rs[j]['state']
        if z['possession'][0]!=1 or z['mode']!='normal' or z['score']!=s['score']:continue
        actual=recovery([v['state'] for v in rs[i:i+50]],s['score'],dict(actor=-2,challenger=-3))
        tag=contest(z);regains.append(dict(secure=actual['secured'],first=n,active=z['active'],covering=tag is not None,
                                           support_won=bool(tag and tag['actor']==n),challenger_won=bool(tag and tag['challenger']==n)))
    return dict(seed=g['seed'],spells=spells,regains=regains)


def audit():
    fs=files();OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(profile=file_hash(BASE/'full-hard-matches/player/features.json'),system=SYSTEM,
        seeds={k:[int(p.stem[6:]) for p in v] for k,v in fs.items()},method='On hard 11v11 in our half, a different outfielder must be within 3.65 metres of the challenging opponent or loose ball. The controlled defender must be within 16 metres and farther from the ball. Compare stepping into the projected ball with covering the line to goal. Preserve the ordinary action. Measure actual movement of the named players, first and secure possession within five seconds, and twenty-second goals. Use the first forty fixtures for learning, the second forty for validation and the third forty for independent confirmation. Evaluate a qualifying context from kickoff on paired full games.'))
    with ProcessPoolExecutor(4) as pool:games=list(pool.map(trace,fs['train']))
    allr=[r for g in games for r in g['regains']];ss=[v for g in games for v in g['spells']];z={}
    for name,rows in [('all',allr),('secure',[v for v in allr if v['secure']]),('brief',[v for v in allr if not v['secure']])]:
        z[name]=dict(n=len(rows),controlled_support=sum(r['covering'] for r in rows),support_won=sum(r['support_won'] for r in rows),challenger_won=sum(r['challenger_won'] for r in rows))
    summary=dict(games=len(games),regains=z,opportunities=len(ss),loose=sum(r['side']==-1 for r in ss),secure=sum(r['secured'] for r in ss),
                 median_distance=median(r['distance'] for r in ss) if ss else None,actions=Counter('step' if r['original']==r['step'] else 'cover' if r['original']==r['cover'] else 'other' for r in ss))
    save(OUT/'observations.json',dict(summary=summary,games=games));print(summary,flush=True)

if __name__=='__main__':audit()
