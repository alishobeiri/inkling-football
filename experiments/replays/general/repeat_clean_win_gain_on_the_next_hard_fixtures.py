"""Independently repeat the unchanged defense context when its clean wins improved in both initial forties."""
from time import sleep

from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import save
from play_counterattack_assignment import stage
from play_crowded_warning import read
from qualify_full_time_pass_value import play
from qualify_hard_demonstration_read import fresh_blocks
from qualify_inkling import file_hash
from qualify_measured_defensive_outcomes import OUT as MEASURED
from qualify_unranked_defender_options import OUT as ORIGINAL
from report_counterattack_cost import verified_fixtures
from study_second_defender import LEDGER
from verify_new_defender_on_unseen_hard_games import verify_blocks

OUT=ORIGINAL/'independent-repeat-of-the-same-defensive-prompt'
TAG='unranked_defender_options'


def wait(path):
    while not path.is_file():
        sleep(5)
    return read(path)


def design():
    target=OUT/'design.json'
    if target.exists():
        return read(target)
    reserved=read(MEASURED/'design.json')
    shared=not any(MEASURED.glob('screen-*/*/match-*.json'))
    if not shared:
        reserved=fresh_blocks('repeat unchanged two-order defense on fresh Hard opponents',
                              [ORIGINAL/'design.json',MEASURED/'design.json'])
    plan={k:reserved[k] for k in ('screen','confirmation')}
    train={s for k in plan for b in read(ORIGINAL/'design.json')[k] for s in b}
    new=[s for k in plan for b in plan[k] for s in b]
    assert len(new)==len(set(new))==80 and not train.intersection(new)
    frozen_json(target,dict(**plan,shared_baseline=shared,feature_sha256=file_hash(ORIGINAL/'player/features.json'),
        method=('Leave the original decision intact. If the first two forties both had more clean wins, fewer '
        'concessions, and no fewer wins, but failed the full gate in one, retest the identical profile on two '
        'fresh forties under the identical original gate on each. Reuse the next scheduled comparison’s '
        'verified baseline if its seeds had no completed fixtures at registration. If both pass, compare the '
        'two defensive variants on the same seeds before replacing a newly selected competing variant. '
        'Never change an unrelated selected player; publish a recommendation if a direct comparison is missing.')))
    return read(target)


def initial_evidence():
    decision=wait(ORIGINAL/'decision.json')
    if decision['qualified'] or len(decision['stages'])!=2:
        return False
    for name in ('screen','confirmation'):
        totals=decision['stages'][name]
        a,b=totals['current'],totals['challenger']
        if not (b['clean_wins']>a['clean_wins'] and b['goals_against']<a['goals_against'] and b['wins']>=a['wins']):
            return False
    return True


def main():
    OUT.mkdir(exist_ok=True)
    plan=design()
    if not initial_evidence():
        save(OUT/'decision.json',dict(replicated=False,played=False,reason='Original study did not meet repeat criteria.'))
        return
    source=read(ORIGINAL/'comparison-player.json')
    reference=LEDGER/source['reference']
    player=ORIGINAL/'player'
    assert file_hash(reference/'features.json')==source['reference_sha256']
    assert file_hash(player/'features.json')==plan['feature_sha256']
    results={}
    for group in ('screen','confirmation'):
        baseline=MEASURED if plan['shared_baseline'] else OUT
        if group=='confirmation' and baseline==MEASURED and not wait(MEASURED/'screen.json')['passed']:
            baseline=OUT
        if baseline==MEASURED:
            # This process owns only the new arm. Never start a second writer in the other study.
            play(group,'challenger',player,plan[group],OUT)
            for i in (1,2):
                wait(baseline/f'{group}-{i}/current/verified-decisions.json')
        results[group]=stage(group,plan[group],root=OUT,participant=player,incumbent=reference,
                             baseline_root=baseline,tag_name=TAG)
        if not results[group]['passed']:
            break
    replicated=len(results)==2 and all(r['passed'] for r in results.values())
    result=dict(played=True,replicated=replicated,stages={k:r['totals'] for k,r in results.items()},
                promoted=False,original_decision=str((ORIGINAL/'decision.json').relative_to(LEDGER)))
    if not replicated:
        save(OUT/'decision.json',result)
        return
    measured=wait(MEASURED/'decision.json')
    selection=read(LEDGER/'selection.json')
    current=LEDGER/selection['player']
    replace=current.resolve()==reference.resolve()
    if measured['qualified'] and plan['shared_baseline'] and current.resolve()==(MEASURED/'player').resolve():
        comparisons={}
        for name in results:
            other=read(MEASURED/(name+'.json'))
            assert [p['seed'] for p in other['pairs']]==[p['seed'] for p in results[name]['pairs']]
            assert [p['current'] for p in other['pairs']]==[p['current'] for p in results[name]['pairs']]
            a,b=other['totals']['challenger'],results[name]['totals']['challenger']
            comparisons[name]=dict(measured=a,neutral=b,passed=bool(qualifies(a,b)))
        result['against_measured']=comparisons
        replace=all(v['passed'] for v in comparisons.values())
    if replace:
        digest=file_hash(player/'features.json')
        cohorts={}
        for root in (ORIGINAL,OUT):
            for name in results:
                scores={p['seed']:p['challenger'] for p in read(root/(name+'.json'))['pairs']}
                label=('original_' if root==ORIGINAL else 'independent_')+name
                cohorts[label]=verified_fixtures(root,name,'challenger',digest,scores)
        games=[v for group in cohorts.values() for v in group]
        assert len(games)==len({v['seed'] for v in games})==160
        series=OUT/'selected-hard-series.json'
        save(series,dict(feature_sha256=digest,fixtures=len(games),cohorts=cohorts,totals=score_totals([v['score'] for v in games])))
        report=str((OUT/'decision.json').relative_to(LEDGER))
        selection.update(selected='Compare two defensive moves in both orders',prior_player=selection['player'],
            player=str(player.relative_to(LEDGER)),feature_sha256=digest,paired_report=report,
            verified_recent_fixture_series=str(series.relative_to(LEDGER)),latest_hard_iteration=report,
            reason='Met the original paired criteria in both forties of a separately registered independent repeat.')
        save(LEDGER/'selection.json',selection)
        result['promoted']=True
    save(OUT/'decision.json',result)
    if result['promoted']:
        # These forty independent seeds were previously reserved before any qualification outcomes;
        # the initial study never played them when its two-cohort gate failed.
        reliability=OUT/'independent-hard-reliability'
        reliability.mkdir(exist_ok=True)
        reserved=read(ORIGINAL/'independent-hard-reliability/fixtures.json')
        used={s for k in ('screen','confirmation') for b in plan[k] for s in b}
        assert not used.intersection(s for b in reserved['seeds'] for s in b)
        check=dict(reserved,feature_sha256=file_hash(player/'features.json'))
        frozen_json(reliability/'design.json',check)
        verify_blocks(player,reliability,check)


if __name__=='__main__':
    main()
