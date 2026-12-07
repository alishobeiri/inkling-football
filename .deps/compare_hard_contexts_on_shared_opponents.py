"""Compare archived Inkling contexts after accounting for which Hard opponents they faced."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from plot_hard_pareto_history import identity
from qualify_unranked_defender_options import OUT as STUDY

OUT=STUDY.parent.parent.parent/'earlier-contexts-on-the-same-hard-opponents'
METRICS=('win','clean_win','goals_for','goals_against')
SHRINKAGE=6.


def extract():
    reference=STUDY/'screen-1/current'
    cfg=read(reference/'settings.json')
    base=identity(reference,cfg)
    groups=defaultdict(list)
    for r in read(Path('runs/charts/all-games-win-rate-over-time.json'))['games']:
        if r['level']=='Hard':
            groups[Path(r['source']).parent].append(r)
    profiles={}
    games=defaultdict(dict)
    for folder,entries in groups.items():
        # Use only completed independent verification from before the current full-match test.
        if folder.is_relative_to(STUDY) or not (folder/'verified-decisions.json').is_file():
            continue
        settings=read(folder/'settings.json')
        if not all(settings.get(k)==cfg[k] for k in ('scenario','view','interval','sampler_checkpoint','action_set')):
            continue
        key=identity(folder,settings)
        proof={v['seed']:v for v in read(folder/'verified-decisions.json')}
        for r in entries:
            s=r['seed']
            if not (p:=proof.get(s)) or p['verified_decisions']!=3001 or p['frames']!=3001:
                continue
            assert r['score']==p['score'] and r['frames']==3001
            assert games[s].setdefault(key,r['score'])==r['score'],(key,s)
            profiles.setdefault(key,str(folder))
    data=dict(active=base,profiles=profiles,results={str(s):v for s,v in games.items() if len(v)>=2})
    assert base in profiles
    return data


def part(seed):
    return int(sha256(f'archived Hard contexts {seed}'.encode()).hexdigest()[:8],16)%2


def common_component(rows,base):
    connected={base}
    while True:
        previous=len(connected)
        for _,v in rows:
            if connected.intersection(v):
                connected.update(v)
        if len(connected)==previous:
            return connected


def design(data,indices):
    rows=[(int(s),v) for s,v in data['results'].items() if part(s) in indices]
    connected=common_component(rows,data['active'])
    keys=sorted(connected)
    at={k:i for i,k in enumerate(keys)}
    groups=[]
    counts=np.zeros(len(keys),dtype=int)
    for seed,v in rows:
        if not connected.intersection(v):
            continue
        ix=np.array([at[k] for k in v])
        scores=np.array([[a>b,a>b==0,a,b] for a,b in v.values()],dtype=float)
        y=(scores-scores.mean(0))/(len(ix)-1)
        center=(np.eye(len(ix))-1/len(ix))/(len(ix)-1)
        groups.append((ix,y,center))
        counts[ix]+=1
    return keys,counts,groups


def effects(keys,groups,base,repeat=None):
    # Removing the mean for each seed compares policies facing the same opponent.
    # Equal total leverage for each seed prevents heavily replayed fixtures dominating.
    mat=np.eye(len(keys))*SHRINKAGE
    rhs=np.zeros((len(keys),len(METRICS)))
    for j,(ix,y,center) in enumerate(groups):
        weight=1 if repeat is None else repeat[j]
        if weight:
            mat[np.ix_(ix,ix)]+=weight*center
            rhs[ix]+=weight*y
    effect=np.linalg.solve(mat,rhs)
    return effect-effect[keys.index(base)]


def passes(v):
    win,clean,gf,ga=v
    return bool(clean>=.02 and win>=0 and ga<=0 and gf-ga>=0)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method=(
        'Use certified, distinct 3001-tick single-player native Hard outcomes from the existing match-history '
        'snapshot. Match main hosted sampler, view, control interval and native action set. Count a policy '
        'once per seed. Exclude the ongoing neutral-defense experiment. Remove the mean score on each seed, '
        'giving each shared seed equal total weight. Fit ridge policy effects with penalty six. Use only '
        'the component connected to the selected policy in each half. Split by a fixed hash of the opponent '
        'seed. Among profiles with >=20 shared seeds in each half, pick one on the first half for estimated '
        'clean wins, requiring >=2 percentage points more clean wins, at least equal wins and goal difference, '
        'and no additional goals conceded. Check the same thresholds on the other half. Repeat whole seeds '
        'for uncertainty. A historical candidate can only enter a fresh paired trial.')))
    if not (OUT/'matched-history.json').exists():
        frozen_json(OUT/'matched-history.json',extract())
    data=read(OUT/'matched-history.json')
    base=data['active']
    ka,na,ga=design(data,{0})
    kb,nb,gb=design(data,{1})
    fa=effects(ka,ga,base)
    eligible=[k for k in ka if k!=base and na[ka.index(k)]>=20 and k in kb and nb[kb.index(k)]>=20]
    favorable=[k for k in eligible if passes(fa[ka.index(k)])]
    best=max(favorable,key=lambda k:tuple(fa[ka.index(k)][[1,0,2]])) if favorable else None
    frozen_json(OUT/'historical-pick.json',dict(policy=best))
    fb=effects(kb,gb,base)
    table=sorted([dict(policy=k,source=data['profiles'][k],screen_n=int(na[ka.index(k)]),
                       held_n=int(nb[kb.index(k)]),screen=fa[ka.index(k)].tolist(),held=fb[kb.index(k)].tolist())
                  for k in eligible],key=lambda r:r['screen'][1],reverse=True)
    result=dict(metrics=METRICS,shared_seeds=len(data['results']),recorded_profiles=len(data['profiles']),
                connected_profiles=[len(ka),len(kb)],connected_seeds=[len(ga),len(gb)],
                eligible=len(eligible),favorable_on_screen=len(favorable),candidate=best,
                passed=bool(best and passes(fb[kb.index(best)])),table=table)
    if best:
        rng=np.random.default_rng(77261)
        b=kb.index(best)
        draws=np.stack([effects(kb,gb,base,rng.multinomial(len(gb),np.full(len(gb),1/len(gb))))[b]
                        for _ in range(300)])
        result.update(held=fb[b].tolist(),held95=np.quantile(draws,[.025,.975],axis=0).T.tolist())
    save(OUT/'comparison.json',result)
    print({k:v for k,v in result.items() if k!='table'},flush=True)


if __name__=='__main__':
    main()
