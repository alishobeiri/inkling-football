"""Compare short pressing decisions with matched uncertainty clustered by hard fixture."""
from collections import defaultdict

import numpy as np

from bootstrap_support_role import wait
from match_store import save
from play_crowded_warning import read
from probe_pressure_before_cross import OUT


def relative(rows,labels):
    seeds=sorted({r[0] for r in rows})
    indices={s:j for j,s in enumerate(seeds)}
    totals=np.zeros((len(seeds),len(labels)+1))
    for seed,changes in rows:
        j=indices[seed]
        totals[j,0]+=1
        totals[j,1:]+=changes
    rng=np.random.default_rng(14588)
    samples=totals[rng.integers(0,len(seeds),(4000,len(seeds)))].sum(1)
    rate=samples[:,1:]/samples[:,0,None]
    return dict(positions=len(rows),fixtures=len(seeds),delta={k:int(v) for k,v in zip(labels,totals[:,1:].sum(0))},
        paired_95pct_per_100_positions={k:list(np.round(np.quantile(100*rate[:,i],[.025,.975]),1)) for i,k in enumerate(labels)})


def main():
    report={}
    for typ in ('constant_physical','unranked_open_loop','unranked_reactive','measured_reactive'):
        by_arm=defaultdict(list)
        if typ=='constant_physical':
            wait(OUT/'physical-results.json')
            while 'new' not in read(OUT/'physical-results.json'):
                from time import sleep
                sleep(4)
            for group in ('screen','confirmation','new'):
                for f in (OUT/group).glob('match-*.json'):
                    for r in read(f):
                        v=r['arms'];a=v['usual']
                        for arm in ('personal','teammate'):
                            b=v[arm]
                            by_arm[arm].append((r['seed'],[int(b['regain'] is not None)-int(a['regain'] is not None),
                                int(b['shot'])-int(a['shot']),b['ga']-a['ga']]))
        elif typ=='unranked_open_loop':
            wait(OUT/'unranked-hosted-choices/results.json')
            for g in ('screen','confirmation','new'):
                for r in read(OUT/'unranked-hosted-choices'/(g+'.json'))['choices']:
                    by_arm['chosen'].append((r['seed'],[r['selected'][k]-r['baseline'][k] for k in ('regained','shot','ga')]))
        else:
            mode='plain' if typ=='unranked_reactive' else 'value'
            wait(OUT/'reactive'/(mode+'-results.json'))
            for g in ('confirmation','new'):
                for f in (OUT/'reactive'/(g+'-'+mode)).glob('seed-*.json'):
                    for r in read(f)['records']:
                        a,b=r['original'],r['candidate']
                        by_arm['chosen'].append((r['seed'],[int(b['regain'] is not None)-int(a['regain'] is not None),
                            int(b['shot'])-int(a['shot']),b['ga']-a['ga']]))
        report[typ]={arm:relative(rs,['regains','opponent_shots_or_headers','goals_against']) for arm,rs in by_arm.items()}
        save(OUT/'paired-pressing-effects.json',report)
        print(typ,{arm:r['delta'] for arm,r in report[typ].items()},flush=True)


if __name__=='__main__':main()
