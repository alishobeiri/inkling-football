"""Compare an older, simpler Inkling context to the selected player on the same new hard fixtures."""
from bootstrap_support_role import wait
from audit_contested_first_touches import OUT as RECENT, PARENT
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT, file_hash
from report_counterattack_cost import verified_fixtures
from report_hard_outlet_iteration import differences
from study_second_defender import LEDGER

OUT = LEDGER/'archived-passing-context-repeat'
ARCHIVE = ROOT/'runs/hard-development/keeper-loft-target/development/hard/to_keeper'


def scorecards(folder, label, group, profile, seeds):
    expected={}
    for j, seed_block in enumerate(seeds,1):
        cert=read(folder/f'{group}-{j}'/label/'verified-decisions.json')
        assert sorted(r['seed'] for r in cert)==seed_block
        expected.update({r['seed']:r['score'] for r in cert})
    verified=verified_fixtures(folder,group,label,file_hash(profile/'features.json'),expected)
    return {r['seed']:r['score'] for r in verified}


def main():
    OUT.mkdir(exist_ok=True)
    design=read(RECENT/'fresh-fixtures.json')
    archived=read(ARCHIVE/'features.json')
    current=read(PARENT/'features.json')
    assert all(k in current and v==current[k] for k,v in archived.items())
    assert all(file_hash(PARENT/n)==file_hash(ARCHIVE/n) for n in ('tactics.txt','sampler-checkpoint.txt'))
    frozen_json(OUT/'design.json',dict(archived=str(ARCHIVE.relative_to(ROOT)),features=file_hash(ARCHIVE/'features.json'),
        omitted_context=sorted(current.keys()-archived.keys()),seeds={k:design[k] for k in ('screen','confirmation')},
        method='An older passing context had favorable hard results across 220 historical seeds. Replay from kickoff using the identical hosted sampler on the same new hard blocks as the first-touch study. Compare against its selected player on both forties, requiring preserved wins, clean wins and goal difference and no extra conceded, plus more clean wins or fewer conceded. Historical and branch results do not count toward this comparison.'))
    play('screen','archived',ARCHIVE,design['screen'],OUT)
    wait(RECENT/'decision.json')
    prior=read(RECENT/'decision.json')
    reference=RECENT/'player' if prior['qualified'] else PARENT
    arm='challenger' if prior['qualified'] else 'current'
    stages={}
    for group in ('screen','confirmation'):
        if group=='confirmation':
            play(group,'archived',ARCHIVE,design[group],OUT)
            play(group,arm,reference,design[group],RECENT/'fresh')
        a=scorecards(RECENT/'fresh',arm,group,reference,design[group])
        b=scorecards(OUT,'archived',group,ARCHIVE,design[group])
        assert set(a)==set(b)
        compare={k:score_totals(list(scores.values())) for k,scores in (('selected',a),('archived',b))}
        passed=qualifies(compare['selected'],compare['archived'])
        stages[group]=dict(totals=compare,passed=passed,paired_interval=differences(
            [dict(current=a[s],early_pass=b[s]) for s in sorted(a)]),
            pairs=[dict(seed=s,selected=a[s],archived=b[s]) for s in sorted(a)])
        save(OUT/(group+'.json'),stages[group])
        if not passed:
            break
    use_old=len(stages)==2 and passed
    ledger=read(LEDGER/'selection.json')
    assert (LEDGER/ledger['player']).resolve()==reference.resolve()
    ref_series=read(RECENT/'selected-hard-series.json')
    active=reference
    if use_old:
        # Store a portable profile next to the other selected players.
        import shutil
        active=OUT/'player'
        active.mkdir(exist_ok=True)
        for n in ('features.json','tactics.txt','sampler-checkpoint.txt'):
            if not (active/n).exists():shutil.copyfile(ARCHIVE/n,active/n)
            assert file_hash(active/n)==file_hash(ARCHIVE/n)
        cohorts={}
    else:
        cohorts=ref_series['cohorts'].copy()
    seen={r['seed'] for rows in cohorts.values() for r in rows}
    for group, study in stages.items():
        label='archived' if use_old else 'selected'
        extra=[dict(seed=r['seed'],score=r[label]) for r in study['pairs'] if r['seed'] not in seen]
        if extra:
            cohorts['archived_passing_context_'+group]=extra
            seen.update(r['seed'] for r in extra)
    fixtures=[r for rows in cohorts.values() for r in rows]
    assert len(fixtures)==len(seen)
    series=dict(feature_sha256=file_hash(active/'features.json'),fixtures=len(fixtures),cohorts=cohorts,
                totals=score_totals([r['score'] for r in fixtures]))
    save(OUT/'selected-hard-series.json',series)
    result=dict(qualified=use_old,stages={k:v['totals'] for k,v in stages.items()},selected=series['totals'])
    if use_old:
        ledger.update(selected='Archived passing context',player=str(active.relative_to(LEDGER)),prior_player=str(reference.relative_to(LEDGER)),
                      reason='The archived context met the complete clean-win and goal criteria on two matched sets of forty.',
                      feature_sha256=series['feature_sha256'],paired_report=str((OUT/'decision.json').relative_to(LEDGER)))
    ledger.update(verified_recent_fixture_series=str((OUT/'selected-hard-series.json').relative_to(LEDGER)),
                  latest_hard_iteration=str((OUT/'decision.json').relative_to(LEDGER)))
    save(LEDGER/'selection.json',ledger)
    save(OUT/'decision.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
