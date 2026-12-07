"""Estimate the eight-second value of handing off a central runner using paired native replays."""
from collections import Counter
from time import sleep

from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from replay_central_carry_cover import OUT as MENUS
from test_one_early_defender_switch import OUT as BRANCH
from validate_switch_cover_probability import OUT as GEOMETRY

OUT = BRANCH / 'value-by-position'
METRICS = ('goals_against', 'stable_regain_by_8s', 'box_before_regain')


def positions(group):
    measured = read(BRANCH / (group+'-comparison.json'))
    forecast = {(r['seed'], r['tick']): r['probability'] for r in read(GEOMETRY / (group+'.json'))}
    shape = {(r['seed'], r['tick']): r['tag'] for p in (MENUS/group).glob('seed-*.json')
             for r in read(p)['records']}
    assert len(measured) == len(shape) == len(forecast)
    rows = []
    for r in measured:
        key = r['seed'], r['tick']
        tag = shape[key]
        # Only the pre-button probability is used. The simulator's actual next shirt is an outcome.
        near = tag['gap'] <= 5
        covered = forecast[key] >= .70
        rows.append(dict(seed=r['seed'], tick=r['tick'], cell=f'{int(near)}-{int(covered)}',
                         predicted_cover=covered, offered=r['offered'],
                         usual=r['usual'], switch=r['switch']))
    assert len({(r['seed'],r['tick']) for r in rows}) == len(rows)
    return rows


def compare(rows, should_switch):
    counts = Counter()
    for r in rows:
        switched = should_switch(r)
        counts['switches'] += switched
        for field in METRICS:
            counts[field] += r['switch' if switched else 'usual'][field]
    return dict(counts)


def fit(rows):
    cells = {}
    for cell in sorted({r['cell'] for r in rows}):
        cases = [r for r in rows if r['cell'] == cell]
        usual, switched = [compare(cases, lambda r: choice) for choice in (False, True)]
        evidence = sum(1 for r in cases if any(r['switch'][k] != r['usual'][k] for k in METRICS))
        covered_fixtures = len({r['seed'] for r in cases})
        score = lambda x: (-x['goals_against'], x['stable_regain_by_8s'], -x['box_before_regain'])
        enabled = covered_fixtures >= 6 and evidence >= 3 and score(switched) > score(usual)
        cells[cell] = dict(fixtures=covered_fixtures, cases=len(cases), discordant=evidence,
                           usual=usual, switch=switched, enabled=enabled)
    return cells


def main():
    OUT.mkdir(exist_ok=True)
    split = read(BRANCH/'design.json')['seeds']
    seeds = [s for blocks in split.values() for b in blocks for s in b]
    assert len(seeds) == len(set(seeds)) == 120
    frozen_json(OUT/'design.json', dict(seeds=split, metrics=list(METRICS), method=(
        'For each sampled central chase, compare one native Switch against the usual opening button. '
        'All subsequent controls come from the same reacting hosted player. Form four cells from the '
        'pre-button carrier gap (within 5 m or farther) and predicted probability of handing control to '
        'a goal-side outfielder (at least 70% or lower). Use only the first forty fixtures to decide in '
        'which cells switching predicts fewer goals in eight seconds, then more stable regains, then '
        'fewer opposing box entries before a regain, breaking exact ties by keeping the ordinary move. '
        'Require at least six distinct training fixtures and three events with discordant outcomes in '
        'a cell. Verify the fixed lookup separately on two further disjoint groups. Benchmark ordinary '
        'play, switching every time, using the goal-side probability alone and the original menu filter. '
        'This estimates paired outcomes at the archived opening, not match wins.')))
    results = {}
    cells = None
    for group in ('development', 'replication', 'prospective'):
        while not (BRANCH/(group+'-comparison.json')).exists() or not (GEOMETRY/(group+'.json')).exists():
            sleep(10)
        rows = positions(group)
        if group == 'development':
            cells = fit(rows)
            frozen_json(OUT/'values.json', cells)
        allowed = {k for k,v in cells.items() if v['enabled']}
        rules = dict(usual=lambda r: False, always=lambda r: True, predicted_cover=lambda r: r['predicted_cover'],
                     original_offer=lambda r: r['offered'], estimated_value=lambda r: r['cell'] in allowed)
        results[group] = dict(positions=len(rows), fixtures_with_opportunities=len({r['seed'] for r in rows}),
                              counts={k:compare(rows, rule) for k,rule in rules.items()})
        save(OUT/'results.json', results)
        print(group, results[group], flush=True)


if __name__ == '__main__':
    main()
