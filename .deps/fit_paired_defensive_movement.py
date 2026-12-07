"""Estimate the difference between defender buttons using same-state native replays."""
from collections import Counter, defaultdict
from math import dist
import json
import numpy as np

from compare_clean_defenses import frozen_json
from defensive_demonstration_context import geometry
from delivery_approach import displacement
from lead_reception import ahead, unit
from match_store import load_match, save
from measure_first_defender_action_values import MATCHES, FRESH, OUT as TURNOVERS
from play_crowded_warning import read
from replay_early_midfield_cover import OUT as MIDFIELD
from short_pass_projection import projected
from shot_preparation import metres
from test_alternative_defensive_heading import OUT as THIRD
from test_unranked_defender_options import OUT as NEUTRAL

OUT = NEUTRAL/'paired-movement-values'
SOURCES = (NEUTRAL, THIRD, TURNOVERS, MIDFIELD, MATCHES/'second-decision-with-the-same-carrier')
METRICS = ('goals_for','goals_against','stable_regain_by_8s','box_before_regain')
REWARD = np.array([1.,-1.,.12,-.05])
RIDGE = 12.
MARGIN = .025


def action_features(game,tick,key):
    s = game['decisions'][tick]['state']
    side,carrier = s['possession']
    if side!=1 or carrier<=0 or not s['active'] or s['mode']!='normal' or s['score'][1]:
        return
    field = geometry(s)
    if not field:
        return
    me = metres(s['ours'][s['active']])
    touch = projected(s,'theirs',carrier,6)
    axis = unit(-54.4-touch[0],-touch[1])
    block = ahead(touch,axis,3)
    delta = displacement(s,key,6,game['features']['defend_wide_delivery']['approach_model'])
    if delta is None:
        return
    end = ahead(me,delta,1)
    toward = (dist(me,touch)-dist(end,touch))/3
    cover = (dist(me,block)-dist(end,block))/3
    inside = (delta[0]*axis[0]+delta[1]*axis[1])/3
    ahead_of_ball = (me[0]-touch[0])*axis[0]+(me[1]-touch[1])*axis[1]
    helper_closer = field['helper_gap']<field['gap']
    close = field['gap']<6
    exposed = not field['goal_side_cover']
    deep = field['depth']<20
    # Common field position cancels when comparing buttons from the very same state.
    return np.array((toward,cover,inside,toward*close,cover*helper_closer,inside*exposed,
                     toward*(ahead_of_ball<0),cover*deep,inside*deep),dtype=float)


def examples(group,sources):
    blocks=read(TURNOVERS/'design.json')[group]
    items=[]
    for block,seeds in enumerate(blocks,1):
        folder=FRESH/f'block-{block}' if group=='fresh' else MATCHES/f'{group}-{block}'/'challenger'
        verified=read(folder/'verified-decisions.json')
        assert sorted(r['seed'] for r in verified if r['verified_decisions']==3001)==seeds
        for seed in seeds:
            pool=defaultdict(dict)
            for src in sources:
                path=src/group/f'seed-{seed}.json'
                for event in read(path)['records']:
                    tick=event['tick']
                    assert event['seed']==seed
                    for k,arm in event['arms'].items():
                        known=pool[tick].setdefault(k,arm)
                        assert known['buttons']==arm['buttons'] and known['end']==arm['end']
            if not pool:
                continue
            g=load_match(folder/f'match-{seed}.json')
            for tick,arms in sorted(pool.items()):
                original=g['decisions'][tick]['reply']
                assert original in arms
                baseline=arms[original]['buttons']
                assert baseline==''.join(r['reply'] for r in g['decisions'][tick:tick+len(baseline)])
                options={}
                for k,arm in sorted(arms.items()):
                    x=action_features(g,tick,k)
                    if x is not None:
                        y=np.array([arm['outcomes'][metric] for metric in METRICS],dtype=float)
                        options[k]=(x,y)
                if len(options)>1 and original in options:
                    items.append((seed,tick,original,options))
    return items


def fit(rows):
    xx=np.eye(9)*RIDGE
    xy=np.zeros((9,len(METRICS)))
    for seed,tick,original,options in rows:
        x,y=map(np.stack,zip(*options.values()))
        x=x-x.mean(axis=0)
        y=y-y.mean(axis=0)
        weight=1/len(options)
        xx+=weight*x.T@x
        xy+=weight*x.T@y
    return np.linalg.solve(xx,xy)


def summarize(rows,weights_by_seed):
    total={'usual':np.zeros(4),'ranked':np.zeros(4)}
    used=Counter()
    diff=defaultdict(lambda:np.zeros(4))
    for seed,tick,original,opts in rows:
        weights=weights_by_seed(seed)
        scores={k:float(x@weights@REWARD) for k,(x,_) in opts.items()}
        best=max(scores,key=scores.get)
        picked=best if scores[best]-scores[original]>=MARGIN else original
        a,b=opts[original][1],opts[picked][1]
        total['usual']+=a
        total['ranked']+=b
        used.update(positions=1,changed=int(picked!=original),
                    different_goal_outcome=int(any((y[:2]!=a[:2]).any() for _,y in opts.values())))
        diff[seed]+=b-a
    a,b=total.values()
    passed=bool(used['changed']>=5 and b[1]<=a[1] and b[0]-b[1]>=a[0]-a[1]
                and (b[1]<a[1] or (b[2]>a[2] and b[3]<=a[3])))
    return dict(usage=dict(used),arms={k:dict(zip(METRICS,map(int,v))) for k,v in total.items()},
                by_game={str(k):v.astype(int).tolist() for k,v in diff.items()},passed=passed)


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(TURNOVERS/'design.json')
    frozen_json(OUT/'design.json',dict(sources=[str(p.relative_to(MATCHES)) for p in SOURCES],
        groups={g:groups[g] for g in ('screen','confirmation','fresh')},ridge=RIDGE,margin=MARGIN,
        metrics=list(METRICS),utility=REWARD.tolist(),method=(
            'Learn only from the first forty development seeds. Compare buttons within the same native state, '
            'deduplicate identical seed/tick/action continuations, and give each state the same weight. '
            'Estimate the effects of approaching the projected touch, shielding the lane or retreating '
            'with and without closer help. Use regularized least squares with a fixed penalty and action '
            'margin. Report out-of-game predictions on training positions and two independent sets of '
            'two-button defender replays. Check native follow-ups and full-match archive identities. '
            'In each held set require five changes, no extra goals against or worse goal difference, '
            'and fewer concessions or more stable regains with no increase in box entries before a regain. '
            'These predictions are diagnostics. Hosted Inkling must choose the moves before a policy advances.')))
    train=examples('screen',SOURCES)
    seeds={r[0] for r in train}
    assert not seeds.intersection(s for g in ('confirmation','fresh') for b in groups[g] for s in b)
    full=fit(train)
    frozen_json(OUT/'fit.json',dict(weights=full.tolist(),training_seeds=sorted(seeds),positions=len(train)))
    leave_one_out={s:fit([r for r in train if r[0]!=s]) for s in seeds}
    report={'development_leave_one_game_out':summarize(train,leave_one_out.__getitem__)}
    for group in ('confirmation','fresh'):
        if any(not (NEUTRAL/group/f'seed-{s}.json').exists() for b in groups[group] for s in b):
            break
        test=examples(group,(NEUTRAL,))
        report[group]=summarize(test,lambda seed:full)
        if not report[group]['passed']:
            break
    save(OUT/'results.json',report)
    print(json.dumps({g:{k:v[k] for k in ('usage','arms','passed')} for g,v in report.items()}),flush=True)


if __name__=='__main__':
    main()
