"""Publish paired hard-match results and count each seed once for the selected profile."""
from collections import Counter

from fit_counterattack_exposure import OUT as STUDY
from match_analysis import score_totals
from match_store import save
from play_counterattack_assignment import CURRENT, INITIAL, OUT as DEFENSE
from play_crowded_warning import read
from play_one_progressive_regain import OUT as PASS
from qualify_inkling import file_hash
from study_second_defender import LEDGER, OUT as PREVIOUS


def verified_fixtures(root, stage, arm, digest, expected):
    found = {}
    for index in (1, 2):
        folder = root / f'{stage}-{index}' / arm
        assert file_hash(folder / 'features.json') == digest
        games = read(folder / 'verified-decisions.json')
        assert len(games) == 20
        for game in games:
            seed = game['seed']
            assert game['verified_decisions'] == game['frames'] == 3001
            assert seed not in found and game['score'] == expected[seed]
            found[seed] = game['score']
    assert found == expected
    return [dict(seed=s, score=found[s]) for s in sorted(found)]


def pass_credit(stage, pairs):
    changed = read(PASS / (stage + '-pass-returns.json'))['changes']
    assert len(changed) == pairs['changed_matches']
    counts = Counter()
    net = Counter()
    by_action = {}
    for case in changed:
        delta = {}
        tag = case['tag']
        key = tag['original'] + ' to ' + tag['alternative']
        button_pair = by_action.setdefault(key, Counter())
        button_pair['changes'] += 1
        for horizon, (old, new) in case['following_goals'].items():
            delta[horizon] = new[0] - new[1] - old[0] + old[1]
            net[horizon] += delta[horizon]
            button_pair[horizon] += delta[horizon]
            direction = 'higher' if delta[horizon] > 0 else 'lower' if delta[horizon] < 0 else 'same'
            counts[horizon + '_' + direction] += 1
        counts['level_at_15s_different_by_full_time'] += delta['15s'] == 0 and delta['full_time'] != 0
        counts['opposite_sign'] += delta['15s'] * delta['full_time'] < 0
    return dict(changed_matches=len(changed), goal_difference_comparisons=counts, net_goal_difference=net,
                paired_goal_difference_by_button=by_action)


def action_bank():
    bank = STUDY / 'first-touch-action-returns'
    result = {}
    for name in ('train', 'check', 'repeat'):
        totals = read(bank / (name + '.json'))
        rows = [r for f in sorted((bank / name).glob('seed-*.json')) for r in read(f)['records']]
        assert len(rows) == totals['positions']
        assert sum(len(r['arms']) for r in rows) == totals['arms']
        different_score = sum(len({(a['gf'], a['ga']) for a in r['arms'].values()}) > 1 for r in rows)
        different_state = sum(len({a['end_hash'] for a in r['arms'].values()}) > 1 for r in rows)
        result[name] = dict(**totals, different_15s_score=different_score, different_15s_state=different_state)
    return result


def main():
    selection = read(LEDGER / 'selection.json')
    player = (LEDGER / selection['player']).resolve()
    digest = file_hash(player / 'features.json')
    assert digest == selection['feature_sha256']
    cohorts = {}
    if player == CURRENT.resolve():
        old = read(PREVIOUS / 'selected-hard-series.json')
        assert old['feature_sha256'] == digest
        cohorts.update(old['cohorts'])

    trials = {}
    returns = {}
    for tag, root in [('defensive_assignment', DEFENSE), ('one_progressive_pass', PASS)]:
        decision = read(root / 'decision.json')
        trials[tag] = dict(qualified=decision['promoted'], stages={})
        for stage in decision['stages']:
            paired = read(root / (stage + '.json'))
            trials[tag]['stages'][stage] = {k: v for k, v in paired.items() if k != 'pairs'}
            if tag == 'one_progressive_pass':
                returns[stage] = pass_credit(stage, paired)
            if player == CURRENT.resolve():
                arm = 'current'
                folder = INITIAL if stage == 'screen' else next(
                    p for p in (root, DEFENSE, PASS) if (p / 'confirmation-1/current/verified-decisions.json').exists())
            elif player == (root / 'player').resolve():
                arm, folder = 'challenger', root
            else:
                continue
            expected = {r['seed']: r[arm] for r in paired['pairs']}
            fixtures = verified_fixtures(folder, stage, arm, digest, expected)
            name = 'counterattack_' + stage
            if name in cohorts:
                assert cohorts[name] == fixtures
            else:
                cohorts[name] = fixtures
    fixtures = [r for rows in cohorts.values() for r in rows]
    assert len({r['seed'] for r in fixtures}) == len(fixtures) and fixtures
    series = dict(fixtures=len(fixtures), feature_sha256=digest,
                  totals=score_totals([r['score'] for r in fixtures]), cohorts=cohorts)
    save(STUDY / 'selected-hard-series.json', series)
    pose = read(STUDY / 'can-the-player-kick/inkling-reads-the-pose/decision.json')
    rank = read(STUDY / 'first-touch-action-returns/learned-estimate/decision.json')
    origin = read(STUDY / 'fresh-concession-origins.json')
    report = dict(selected_player=selection['player'], feature_sha256=digest,
                  selected_fixtures=series['fixtures'], selected_totals=series['totals'],
                  full_match_trials=trials, single_pass_paired_returns=returns,
                  first_touch_native_branches=action_bank(),
                  pose_prompt=pose, learned_action_values=rank,
                  fitted_regain_policy=read(STUDY/'first-touch-action-returns/one-split-policy/decision.json'),
                  counterattack_risk_prompt=read(STUDY / 'first-touch-outlets/decision.json'),
                  defensive_transitions={s: {k: v for k, v in r.items() if k != 'cases'}
                          for s, r in read(DEFENSE / 'first-changed-assignments.json').items()},
                  turnover_risk='calibration.json', contact_by_motion='can-the-player-kick/kick-estimate/calibration.json',
                  native_kick_check=read(STUDY / 'interception-location-check.json'),
                  new_incumbent_concessions={k: v for k, v in origin.items() if k != 'events'},
                  approach_before_contact=read(STUDY/'regain-approach.json'),
                  time_until_opponent_control=read(STUDY/'regain-contact-timing.json'),
                  approaching_the_duel=read(STUDY/'goal-side-before-contact/decision.json'),
                  pass_replay_integrity=read(PASS/'prompt-routing-check.json'),
                  charts=['hard-match-results.png', 'turnover-risk-and-kick-contact.png'],
                  replay=read(STUDY / 'kick-phase-clip.json'),
                  paired_pass_replay=str((PASS/'one-pass-from-a-draw-to-a-win.mp4').relative_to(STUDY)))
    save(STUDY / 'iteration-results.json', report)
    selection.update(latest_hard_iteration=str((STUDY / 'iteration-results.json').relative_to(LEDGER)),
                     verified_recent_fixture_series=str((STUDY / 'selected-hard-series.json').relative_to(LEDGER)),
                     next_target='Expand the paired full-time returns for passing versus carrying at pressured regains. Sample one eligible decision per fixture, distinguish a carry-to-pass change from selecting a different pass, and validate the learned ranking against clean wins and goals on fresh hard opponents.')
    save(LEDGER / 'selection.json', selection)
    print('Selected hard games', series['fixtures'], series['totals'])
    print('Single-pass returns', returns)
    print('Native action bank', report['first_touch_native_branches'])


if __name__ == '__main__':
    main()
