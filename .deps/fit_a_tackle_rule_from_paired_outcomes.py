"""Fit a single field-geometry split to observed differences between standing and sliding."""
from collections import Counter
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_evals import verified_game
from match_store import save
from play_crowded_warning import read
from test_the_path_of_a_sliding_challenge import OUT, METRICS, folders, path_info, training

DEST = OUT / 'one-split-action-value'
# The units and normalization come from path_info. All cuts are fixed before fitting.
CUTS = ((0, (0.75, 1, 1.25)), (1, (-.5, 0, .5)), (2, (.25, .5, .75)),
        (3, (-.5, 0, .5)), (4, (.25, .5, .75)), (5, (-.4, .4)),
        (6, (.5,)), (7, (.5,)), (8, (.5,)), (9, (.25, .75)))


def totals(rows, picks):
    out = Counter({m:0 for m in METRICS})
    for row, slide in zip(rows, picks, strict=True):
        out.update(row['outcomes']['slide' if slide else 'standing'])
    return dict(out)


def score(c):
    return (10*(c['goals_for']-c['goals_against']) + c['stable_regain_by_8s']
            - c['own_half_free_kicks'] - .5*c['box_before_regain'] - 3*c['own_half_penalties'] - 3*c['our_dismissals'])


def pick(rule, row):
    if rule is None:
        return False
    feature, cut, greater = rule
    return (row['x'][feature] > cut) == greater


def fit(rows):
    baseline = totals(rows, [False]*len(rows))
    best_rule = None
    best_gain = 0
    for j,cuts in CUTS:
        for cut in cuts:
            for greater in (False,True):
                rule = (j,cut,greater)
                picks = [pick(rule, r) for r in rows]
                support = {r['seed'] for r,yes in zip(rows,picks) if yes}
                if len(support)<6 or sum(picks)<8:
                    continue
                result = totals(rows,picks)
                if any(result[k]>baseline[k] for k in ('goals_against','own_half_free_kicks','own_half_penalties','our_dismissals')):
                    continue
                gain = score(result)-score(baseline)
                if gain>best_gain:
                    best_gain,best_rule = gain,rule
    return best_rule


def report(rows,picks):
    a,b = totals(rows,[False]*len(rows)),totals(rows,picks)
    preventable = sum(r['outcomes']['slide']['goals_against'] < r['outcomes']['standing']['goals_against'] for r in rows)
    prevented = sum(yes and r['outcomes']['slide']['goals_against'] < r['outcomes']['standing']['goals_against']
                    for r,yes in zip(rows,picks))
    accepted = (sum(picks)>=3 and all(b[k]<=a[k] for k in ('goals_against','own_half_free_kicks','own_half_penalties','our_dismissals'))
                and score(b)>score(a) and (b['goals_against']<a['goals_against'] or b['stable_regain_by_8s']>a['stable_regain_by_8s']))
    return dict(positions=len(rows),seeds=len({r['seed'] for r in rows}),slides=sum(picks),standing=a,
                selected=b,preventable=preventable,prevented=prevented,gain=score(b)-score(a),passed=accepted)


def load_holdout(phase):
    out=[]
    for folder in folders()[phase]:
        for record in read(folder/'verified-decisions.json'):
            seed=record['seed']
            rows=read(OUT/phase/f'seed-{seed}.json')['records']
            if not rows:
                continue
            game=verified_game(folder,seed)
            for r in rows:
                x,_=path_info(game['decisions'],r['tick'])
                out.append(dict(seed=seed,tick=r['tick'],x=x,outcomes={
                    name:{k:r['arms'][button]['outcomes'][k] for k in METRICS}
                    for name,button in [('standing',r['choices']['usual']),('slide','t')]}))
    return out


def main():
    DEST.mkdir(exist_ok=True)
    frozen_json(DEST/'design.json',dict(cuts=[[f,list(c)] for f,c in CUTS],
        method='Fit one geometry split on the 70 original duels with a minimum of eight duels from six seeds '
        'in the slide leaf. Weight net goals ten, stable regains one, home-half free kicks minus one, '
        'box entries minus one half and penalties and dismissals minus three each. Exclude training rules '
        'that increase concessions, home-half free kicks, penalties or dismissals. Check leave-one-match-out '
        'selection. Require at least three slides, greater utility, fewer concessions or more stable regains '
        'and no higher counts for the four safeguards at every stage. Only then try the frozen rule '
        'on validation and subsequently test. This is a diagnostic baseline for a future prompt.'))
    data=training()
    rule=fit(data)
    by_seed={s:fit([r for r in data if r['seed']!=s]) for s in sorted({r['seed'] for r in data})}
    reports={'leave_one_match_out':report(data,[pick(by_seed[r['seed']],r) for r in data])}
    seen={r['seed'] for r in data}
    for phase in ('validation','test'):
        if not rule or not all(v['passed'] for v in reports.values()):
            break
        rows=load_holdout(phase)
        seeds={r['seed'] for r in rows}
        assert not seen.intersection(seeds)
        seen.update(seeds)
        reports[phase]=report(rows,[pick(rule,r) for r in rows])
    save(DEST/'result.json',dict(rule=rule,reports=reports,advance_to_hosted='test' in reports and reports['test']['passed']))
    for phase,r in reports.items():
        print(phase,r,flush=True)


if __name__=='__main__':
    main()
