"""Learn within-position control differences, then test Inkling's frozen menu from kickoff."""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

import numpy as np

from audit_contested_first_touches import OUT, PREVIOUS, PARENT
from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from first_touch_control import SYSTEM, action_features, eligible, rank
from match_analysis import score_totals
from match_store import save
from play_counterattack_assignment import stage
from play_crowded_warning import read
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT, file_hash
from report_counterattack_cost import verified_fixtures
from study_second_defender import LEDGER


def balance(arm):
    sides = arm['sides']
    values = []
    for horizon in (5, 8, 12):
        window = sides[horizon-3:horizon]
        values.append(int(all(v == 0 for v in window)) - int(all(v == 1 for v in window)))
    return sum(values) / len(values)


def examples(group):
    results = []
    for p in sorted((OUT/group).glob('match-*.json')):
        for r in read(p):
            f = r['observed']
            if not eligible(f):
                continue
            keys = list(r['arms'])
            x = np.array([action_features(f, k) for k in keys])
            y = np.array([balance(r['arms'][k]) for k in keys])
            results.append((r, keys, x - x.mean(0), y - y.mean()))
    return results


def fit(examples, penalty):
    x = np.concatenate([a[2] for a in examples])
    y = np.concatenate([a[3] for a in examples])
    return np.linalg.solve(x.T @ x + penalty*np.eye(x.shape[1]), x.T @ y)


def compare(examples, weights, margin):
    totals = dict(positions=len(examples), changes=0, better=0, worse=0, net=0., our_stable_eight=0, opponent_stable_eight=0)
    for r, keys, x, y in examples:
        values = x @ weights
        old, new = keys.index(r['original']), int(values.argmax())
        if values[new] - values[old] < margin or old == new:
            continue
        delta = y[new] - y[old]
        totals['changes'] += 1
        totals['better'] += int(delta > 1e-8)
        totals['worse'] += int(delta < -1e-8)
        totals['net'] += float(delta)
        arms = r['arms']
        for side, name in ((0, 'our_stable_eight'), (1, 'opponent_stable_eight')):
            def held(key):
                return int(all(v == side for v in arms[key]['sides'][5:8]))
            totals[name] += held(keys[new]) - held(keys[old])
    return totals


def prepare():
    wait(OUT/'first-touch-audit.json')
    train = examples('screen') + examples('new')
    seeds = sorted({a[0]['seed'] for a in train})
    Random(594820).shuffle(seeds)
    folds = {seed: i % 5 for i, seed in enumerate(seeds)}
    choices = []
    for penalty in (3., 30., 150.):
        estimates = []
        for fold in range(5):
            valid = [a for a in train if folds[a[0]['seed']] == fold]
            weights = fit([a for a in train if folds[a[0]['seed']] != fold], penalty)
            estimates.append((valid, weights))
        for margin in (.025, .05, .10, .15):
            parts = [compare(valid, weights, margin) for valid, weights in estimates]
            choices.append(dict(penalty=penalty, margin=margin, changes=sum(p['changes'] for p in parts),
                                net=sum(p['net'] for p in parts), positive_folds=sum(p['net'] > 0 for p in parts)))
    chosen = max(choices, key=lambda v: (v['net'], v['positive_folds'], v['margin']))
    weights = fit(train, chosen['penalty'])
    cfg = dict(system=SYSTEM, weights=weights.tolist(), margin=chosen['margin'])
    player = OUT/'player'
    player.mkdir(exist_ok=True)
    features = read(PARENT/'features.json')
    features['lead_contact']['first_touch_control'] = cfg
    frozen_json(player/'features.json', features)
    for name in ('tactics.txt', 'sampler-checkpoint.txt'):
        if not (player/name).exists():
            shutil.copyfile(PARENT/name, player/name)
        assert file_hash(player/name) == file_hash(PARENT/name)
    frozen_json(OUT/'model-fit.json', dict(fixtures=len(seeds), positions=len(train), chosen=chosen, candidates=choices))
    held = examples('confirmation')
    for r, keys, x, _ in held:
        best, gain = rank(r['observed'], cfg['weights'])
        forecast = x @ weights
        assert abs(forecast.max() - forecast[keys.index(best)]) < 1e-9
        assert abs(gain - (forecast.max() - forecast[keys.index(r['original'])])) < 1e-9
    check = {name:compare(rows, weights, chosen['margin']) for name, rows in (
        ('all', held), ('reactive', [a for a in held if a[0]['reactive']]))}
    save(OUT/'held-control-estimates.json', check)
    print('Frozen first-touch estimates', chosen, check, flush=True)
    return player


def plan():
    manifest = OUT/'fresh-fixtures.json'
    if not manifest.exists():
        used = {int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
        rng = Random('hard 11v11 paired first-contact approach, stable possession')
        seeds = []
        while len(seeds) < 80:
            seed = rng.randrange(30000000, 1900000000)
            if seed not in used and seed % 2 == len(seeds) % 2:
                seeds.append(seed)
                used.add(seed)
        frozen_json(manifest, dict(screen=[sorted(seeds[:20]), sorted(seeds[20:40])],
                    confirmation=[sorted(seeds[40:60]), sorted(seeds[60:])], incumbent=file_hash(PARENT/'features.json'),
                    method='Fit within-position movement effects on three consecutive ticks of possession at 0.5, 0.8 and 1.2 seconds. Group cross-validation by training fixture. Change only a directional or idle choice; allow a new menu at most once every six seconds while protecting a clean sheet. Count actual game results on independent paired hard kickoffs. Both fresh forties must maintain wins, clean wins and goal difference, concede no more, and strictly improve clean wins or goals conceded.'))
    return read(manifest)


def publish(qualified, results, player):
    active, arm = (player, 'challenger') if qualified else (PARENT, 'current')
    digest = file_hash(active/'features.json')
    prior = read(PREVIOUS/'selected-hard-series.json')
    if not qualified:
        assert prior['feature_sha256'] == digest
    cohorts = {} if qualified else prior['cohorts'].copy()
    for group, result in results.items():
        pairs = {row['seed']:row[arm] for row in result['pairs']}
        cohorts['sustained_first_touch_'+group] = verified_fixtures(OUT/'fresh', group, arm, digest, pairs)
    games = [r for group in cohorts.values() for r in group]
    assert len({r['seed'] for r in games}) == len(games)
    series = dict(feature_sha256=digest, fixtures=len(games), cohorts=cohorts, totals=score_totals([r['score'] for r in games]))
    save(OUT/'selected-hard-series.json', series)
    report = dict(qualified=qualified, stages={g:r['totals'] for g,r in results.items()},
                  held=read(OUT/'held-control-estimates.json'), selected=series['totals'])
    save(OUT/'decision.json', report)
    ledger = read(LEDGER/'selection.json')
    assert (LEDGER/ledger['player']).resolve() in (PARENT.resolve(), active.resolve())
    if qualified:
        ledger.update(selected='Movement to secure the first touch', player=str(active.relative_to(LEDGER)),
                      prior_player=str(PARENT.relative_to(LEDGER)), feature_sha256=digest,
                      paired_report=str((OUT/'decision.json').relative_to(LEDGER)),
                      reason='Qualified separately on two new paired sets of forty full hard games.')
    ledger.update(verified_recent_fixture_series=str((OUT/'selected-hard-series.json').relative_to(LEDGER)),
                  latest_hard_iteration=str((OUT/'decision.json').relative_to(LEDGER)),
                  next_target='Review first concessions in the new full hard games and identify the next controllable source of goals.')
    save(LEDGER/'selection.json', ledger)
    print(report, flush=True)


def main():
    design = plan()
    assert design['incumbent'] == file_hash(PARENT/'features.json')
    with ThreadPoolExecutor(2) as pool:
        baseline = pool.submit(play, 'screen', 'current', PARENT, design['screen'], OUT/'fresh')
        player = prepare()
        challenger = pool.submit(play, 'screen', 'challenger', player, design['screen'], OUT/'fresh')
        baseline.result()
        challenger.result()
    results = {}
    for group in ('screen', 'confirmation'):
        result = stage(group, design[group], root=OUT/'fresh', participant=player, incumbent=PARENT, tag_name='first_touch_control')
        results[group] = result
        if not result['passed']:
            break
    publish(len(results) == 2 and result['passed'], results, player)


if __name__ == '__main__':
    main()
