"""Check whether Inkling changes the defensive button at better times than an equally frequent switch."""
from collections import Counter, defaultdict
from math import dist
import numpy as np

from match_store import load_match, save
from measure_first_defender_action_values import FRESH, MATCHES
from play_crowded_warning import read
from player_context import messages_at
from defensive_demonstration_context import SCOUT
from shot_preparation import metres
from test_unranked_defender_options import OUT

METRICS=('goals_for','goals_against','stable_regain_by_8s','their_box_entry')


def analyze(group,blocks):
    all_rows=[]
    for index,seeds in enumerate(blocks,1):
        d=FRESH/f'block-{index}' if group=='fresh' else MATCHES/f'{group}-{index}'/'challenger'
        for seed in seeds:
            rows=read(OUT/group/f'seed-{seed}.json')['records']
            if not rows:
                continue
            g=load_match(d/f'match-{seed}.json')
            for row in rows:
                tick=row['tick']
                buttons=row['choices']
                usual=buttons['usual']
                alt,=set(row['arms'])-{usual}
                voted=buttons['basic'] if buttons['basic']==buttons['valued'] else usual
                pattern=SCOUT.fullmatch(messages_at(g,tick)[1]['content'])
                strength,first,second=pattern.groups()
                assert {first,second}=={usual,alt}
                s=g['decisions'][tick]['state']
                ball=metres(s['ball'])
                close=dist(ball,metres(s['ours'][s['active']]))<7
                stratum=(strength,ball[0]+54.4<20,close)
                ys=[np.array([arm['outcomes'][k] for k in METRICS],dtype=float) for arm in
                    (row['arms'][usual],row['arms'][alt])]
                all_rows.append((stratum,*ys,voted!=usual))
    groups=defaultdict(list)
    for i,(st,a,b,switched) in enumerate(all_rows):
        groups[st].append(i)
    base=np.stack([r[1] for r in all_rows])
    delta=np.stack([r[2]-r[1] for r in all_rows])
    changed=np.array([r[3] for r in all_rows])
    fitted=base.sum(0)+delta[changed].sum(0)
    expected=base.sum(0)
    rng=np.random.default_rng(192281)
    placebo=np.tile(expected,(4000,1))
    for ix in groups.values():
        switches=int(changed[ix].sum())
        expected+=delta[ix].sum(0)*switches/len(ix)
        if switches:
            # Draw exactly the same number of alternative buttons in each field/ranking stratum.
            keep=np.argsort(rng.random((len(placebo),len(ix))),axis=1)[:,:switches]
            placebo+=delta[ix][keep].sum(1)
    counts=Counter()
    for i,d in enumerate(delta):
        if d[1]<0:
            counts.update(preventable=1,prevented=int(changed[i]))
        if d[1]>0:
            counts.update(new_concession_possible=1,new_concession=int(changed[i]))
    def named(values):
        return {k:round(float(v),2) for k,v in zip(METRICS,values,strict=True)}
    return dict(positions=len(all_rows),changed=int(changed.sum()),concessions=counts,
        usual=named(base.sum(0)),always_other=named(base.sum(0)+delta.sum(0)),
        two_orders=named(fitted),same_rate_random=named(expected),
        randomization_95_range=[named(x) for x in np.percentile(placebo,[2.5,97.5],axis=0)])


def main():
    results={}
    groups=read(OUT/'design.json')['groups']
    for name,blocks in groups.items():
        if any(not (OUT/name/f'seed-{s}.json').exists() for b in blocks for s in b):
            break
        results[name]=analyze(name,blocks)
    save(OUT/'which-switches-helped.json',dict(method=(
        'Both native continuations are observed at each state. Compare Inkling’s consensus choice with '
        'always choosing the other button and random assignment of the same number of changes within '
        'strata of demonstration strength, distance to our goal line and distance to the ball. '
        'These are direct eight-second outcomes. Randomization ranges describe timing at these sampled '
        'positions, not uncertainty in the complete-match win rate.'),groups=results))
    for name,o in results.items():
        print(name,o['positions'],o['concessions'],
              {k:o[k]['goals_against'] for k in ('usual','always_other','two_orders','same_rate_random')},flush=True)


if __name__=='__main__':
    main()
