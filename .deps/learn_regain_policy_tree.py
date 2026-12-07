"""Fit a one-split policy directly to paired hard-game rewards and test it on disjoint fixtures."""
from collections import Counter
from itertools import product
from statistics import median

from collect_first_touch_action_values import OUT as BANK, sources
from compare_clean_defenses import frozen_json
from match_store import load_match, save
from measure_first_touch_kick_window import OUT as PHASE
from play_crowded_warning import read
from pass_delivery_value import routes

OUT = BANK / 'one-split-policy'
ROLES = ('original', 'ground', 'run')
FEATURES = ('body_set', 'kick_chance', 'ahead', 'ground_is_original')


def data(group):
    obs_path = PHASE / 'inkling-reads-the-pose' / group
    poses = {(r['seed'], r['tick']): r for f in sorted(obs_path.glob('match-*.json')) for r in read(f)}
    rows = []
    paths = {int(p.stem[6:]): p for p in sources()[group]}
    for f in sorted((BANK / group).glob('seed-*.json')):
        game = load_match(paths[int(f.stem[5:])])
        for r in read(f)['records']:
            tag = r['tag']
            arm = tag['ground']
            obs = poses[r['seed'], r['tick']]
            assert obs['tag'] == tag and arm in obs['chances']
            body = obs['motion'] in ('running','controlling','trapping')
            rows.append(dict(seed=r['seed'], tag=tag, arms=r['arms'],
                             x=dict(body_set=int(body),kick_chance=obs['chances'][arm],
                                   ahead=int(routes(game['decisions'][r['tick']]['state'])[arm]['gain']>0),
                                   ground_is_original=int(arm==tag['original']))))
    assert len(set(r['seed'] for r in rows)) == 40 and len(rows) == len(poses)
    return rows


def action(row, policy):
    role = policy['high'] if row['x'][policy['feature']] >= policy['cut'] else policy['low']
    return row['tag'][role]


def total(rows, policy):
    counts = Counter()
    for r in rows:
        original = r['tag']['original']
        k = action(r,policy)
        v = r['arms'][k]
        counts.update(gf=v['gf'],ga=v['ga'],changed=k!=original,lost=v['own_half_loss'],
                      safe_outlet=v['outlet'] and not v['own_half_loss'])
    return counts


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(features=FEATURES,roles=ROLES,method=
        'Fit a single binary split with a role (ordinary, ground pass or forward carry) in each leaf. Pre-action body motion, pass feasibility, direction of pass, and ordinary action are available. Require 20 training decisions per leaf. Optimize paired 15-second goals for minus twice goals against with a small action-change penalty. Use five match-grouped training folds to exclude rules with negative median or a majority of nonpositive returns. Freeze the winner then evaluate it on two distinct forties. Require at least eight changes, no extra goals against and strictly improved goal difference in each held set.'))
    train = data('train')
    base=dict(feature='body_set',cut=.5,low='original',high='original')
    seeds = sorted({r['seed'] for r in train})
    folds = [[r for r in train if r['seed'] in seeds[j::5]] for j in range(5)]
    fixed = [total(rows,base) for rows in folds]
    candidates = []
    for feature in FEATURES:
        cut = median(r['x'][feature] for r in train) if feature=='kick_chance' else .5
        low = sum(r['x'][feature] < cut for r in train)
        if min(low,len(train)-low) < 20:
            continue
        for a,b in product(ROLES,repeat=2):
            policy=dict(feature=feature,cut=cut,low=a,high=b)
            results = [total(rows,policy) for rows in folds]
            rewards = [v['gf']-c['gf']-2*(v['ga']-c['ga']) for v,c in zip(results,fixed)]
            if sum(value>0 for value in rewards)<3 or median(rewards)<0:
                continue
            score=sum(rewards)-.02*sum(v['changed'] for v in results)
            candidates.append((score,policy,rewards))
    best=max(candidates,key=lambda c:c[0]) if candidates else (0,base,[0]*5)
    frozen_json(OUT/'policy.json',dict(policy=best[1],training_rewards=best[2],objective=best[0],
                                       positive_majority_candidates=len(candidates)))
    groups={}
    for group, rows in [('train',train),('check',data('check')),('repeat',data('repeat'))]:
        a,b = total(rows,base),total(rows,best[1])
        oracle = sum(max(v['gf']-2*v['ga'] for v in r['arms'].values()) for r in rows)
        ok=b['changed']>=8 and b['ga']<=a['ga'] and b['gf']-b['ga']>a['gf']-a['ga']
        groups[group]=dict(positions=len(rows),current=a,tree=b,qualified=ok,
                           oracle_reward=oracle,ordinary_reward=a['gf']-2*a['ga'])
    result=dict(qualified=all(groups[k]['qualified'] for k in ('check','repeat')),groups=groups)
    save(OUT/'decision.json',result)
    print(best,groups,flush=True)


if __name__=='__main__':
    main()
