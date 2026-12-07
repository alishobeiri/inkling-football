"""Ask the selected Inkling for the same turnover button with its current motion made explicit."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from statistics import median
from time import sleep

from compare_clean_defenses import frozen_json
from delivery_approach import displacement, movement
from hard_defense_rl import SYSTEM
from lead_reception import ahead
from match_store import load_match, save
from measure_first_defender_action_values import FRESH, MATCHES, OUT as BRANCHES, openings
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_inkling import file_hash
from sampling_protocol import displayed_keys
from short_pass_projection import projected
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player
from turnover_running_start import observations

OUT = BRANCHES/'show-actual-running-direction'
METRICS = ('goals_for','goals_against','stable_regain_by_8s','box_before_regain')


def errors(rows, t, tag, model):
    s = rows[t]['state']
    key = rows[t]['reply']
    delta = displacement(s, key, 6, model)
    if delta is None:
        return {}
    actor, carrier = tag['actor'], tag['carrier']
    expected = movement(s, key)
    # Only score a held-direction forecast when the game actually kept the input
    # and control of the shirt. The mobile-carrier approximation is checked separately.
    for r in rows[t:t+6]:
        z = r['state']
        if z['active'] != actor or z['mode'] != 'normal' or movement(z, r['reply']) != expected:
            return {}
    z = rows[t+6]['state']
    if z['mode'] != 'normal' or z['active'] != actor or z['score'] != s['score']:
        return {}
    end = ahead(metres(s['ours'][actor]), delta, 1)
    e = {'held_defender':round(dist(end, metres(z['ours'][actor])), 3)}
    if all(r['state']['possession'] == [1,carrier] for r in rows[t:t+7]):
        e['same_carrier'] = round(dist(projected(s,'theirs',carrier,6), metres(z['theirs'][carrier])), 3)
    return e


def decisions(folder, target, seed, cache):
    result = target / f'seed-{seed}.json'
    if result.exists():
        return
    game = load_match(folder / f'match-{seed}.json')
    assert game['seed'] == seed and game['finished'] and game['features']['first_defender_at_loss']['wording'] == 'plain'
    model = game['features']['defend_wide_delivery']['approach_model']
    rows = game['decisions']
    records = []
    for t, _, plain, _, tag in openings(game):
        variants = observations(rows[t]['state'], plain, tag, model)
        assert all(list(displayed_keys(txt,prompt_keys(SYSTEM))) == tag['options'] for txt in variants.values())
        usual = rows[t]['reply']
        assert cache.choose(plain,SYSTEM) == usual
        choices = {'usual':usual, **{k:cache.choose(txt,SYSTEM) for k,txt in variants.items()}}
        records.append(dict(tick=t, choices=choices, errors_m=errors(rows,t,tag,model)))
    save(result,dict(seed=seed,records=records))


def summarize(group, blocks):
    totals = {arm: Counter() for arm in ('usual','motion','distances')}
    samples = Counter()
    residuals = {'held_defender':[], 'same_carrier':[]}
    for seed in (s for block in blocks for s in block):
        choices = read(OUT/group/f'seed-{seed}.json')['records']
        paired = read(BRANCHES/group/f'seed-{seed}.json')['records']
        assert [r['tick'] for r in choices] == [r['tick'] for r in paired]
        for row, p in zip(choices,paired,strict=True):
            assert p['choices']['usual'] == row['choices']['usual']
            samples['positions'] += 1
            for metric, value in row['errors_m'].items():
                residuals[metric].append(value)
            for arm,key in row['choices'].items():
                o = p['arms'][key]['outcomes']
                totals[arm].update({k:int(o[k]) for k in METRICS})
                totals[arm]['changed'] += key != p['choices']['usual']
    return dict(**samples,arms=totals,forecast_errors_m={
        k:dict(n=len(v),median=median(v) if v else None) for k,v in residuals.items()})


def value(arm):
    return (-arm['goals_against'], arm['goals_for']-arm['goals_against'],
            arm['stable_regain_by_8s'], -arm['box_before_regain'])


def improves(a,b):
    return (b['changed'] >= 5 and b['goals_against'] <= a['goals_against'] and
            b['goals_for']-b['goals_against'] >= a['goals_for']-a['goals_against'] and
            (b['goals_against'] < a['goals_against'] or b['stable_regain_by_8s'] > a['stable_regain_by_8s']))


def main():
    OUT.mkdir(exist_ok=True)
    stages = read(BRANCHES/'design.json')
    groups = {g:stages[g] for g in ('screen','confirmation','fresh')}
    assert len({s for blocks in groups.values() for b in blocks for s in b}) == 120
    frozen_json(OUT/'design.json',dict(groups=groups,feature_sha256=stages['feature_sha256'],
        method='Replay the actual selected defender at the same trigger, using identical legal buttons '
        'in identical order. Show either actual velocity and relative closing speed, or also estimated '
        'distances to the carrier and goal-side blocking point after holding each heading for 0.6 s. '
        'Every offered opening button has an independently verified 8 s reacting branch. Join by '
        'fixture, tick and button. Pick one wording on the first forty by goals against, goal '
        'difference, stable regains and box entries. Require at least five changes, no extra '
        'concessions, no worse goal difference, and fewer concessions or more stable regains in '
        'each of the three sets before considering full games.'))
    cache = cached_player(MATCHES/'player')
    results = {}
    chosen = None
    try:
        for group,blocks in groups.items():
            target = OUT/group
            target.mkdir(exist_ok=True)
            for i, seeds in enumerate(blocks, 1):
                folder = FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
                while not (folder/'verified-decisions.json').is_file():
                    sleep(10)
                assert file_hash(folder/'features.json') == stages['feature_sha256']
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001) == seeds
                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(lambda s:decisions(folder,target,s,cache),seeds))
            while not (BRANCHES/'returns.json').exists() or group not in read(BRANCHES/'returns.json'):
                sleep(10)
            result = summarize(group,blocks)
            arms = result['arms']
            if group=='screen':
                eligible = [k for k in ('motion','distances') if improves(arms['usual'],arms[k])]
                chosen = max(eligible,key=lambda k:value(arms[k])) if eligible else None
                frozen_json(OUT/'chosen.json',dict(wording=chosen))
            passed = bool(chosen and improves(arms['usual'],arms[chosen]))
            results[group] = dict(**result,chosen=chosen,passed=passed)
            save(OUT/'results.json',results)
            print(group,results[group],flush=True)
            if not passed:
                break
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    frozen_json(OUT/'decision.json',dict(wording=chosen,
        advance=len(results)==3 and all(r['passed'] for r in results.values())))


if __name__=='__main__':
    main()
