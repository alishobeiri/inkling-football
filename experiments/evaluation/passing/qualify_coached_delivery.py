"""Test coached cross defense with visible projected movement on fresh paired hard fixtures."""
from random import Random
import shutil

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from match_analysis import score_totals
from match_store import save
from play_counterattack_assignment import stage
from play_crowded_warning import read
from qualify_inkling import ROOT, file_hash
from report_counterattack_cost import verified_fixtures
from study_second_defender import LEDGER
from trace_wide_deliveries import OUT as CROSS

OUT = CROSS / 'coached-defender-approach'


def fixtures():
    manifest = OUT / 'design.json'
    if manifest.exists():
        return read(manifest)
    OUT.mkdir(exist_ok=True)
    reserved = read(CROSS / 'paired-fixtures.json')
    used = {s for group in ('screen', 'confirmation') for block in reserved[group] for s in block}
    used.update(int(p.stem[6:]) for p in (ROOT / 'runs').rglob('match-*.json') if p.stem[6:].isdigit())
    rng = Random('native crossing forecast with coached priorities and achievable movement')
    seeds = []
    while len(seeds) < 80:
        seed = rng.randrange(30_000_000, 1_900_000_000)
        if seed not in used and seed % 2 == len(seeds) % 2:
            seeds.append(seed)
            used.add(seed)
    frozen_json(manifest, dict(
        screen=[sorted(seeds[:20]), sorted(seeds[20:40])],
        confirmation=[sorted(seeds[40:60]), sorted(seeds[60:])],
        system_sha256=file_hash(CROSS / 'coaching/system.txt'),
        movement_estimate_sha256=file_hash(CROSS / 'defender-momentum/model.json'),
        forecast=read(CROSS / 'forecast.json'),
        comparison='Both profiles use the same hosted checkpoint, fixed buttons, and fresh hard opponents from kickoff. Compare the most recently selected player against the coached cross prompt with the usual choice explicitly labeled and the short projected run shown for each eligible heading. Use the original clean-win, win, concession and goal-difference thresholds separately in two groups of forty.'))
    return read(manifest)


def main():
    design = fixtures()
    wait(CROSS / 'decision.json')
    if (OUT / 'decision.json').exists():
        return
    selection = read(LEDGER / 'selection.json')
    earlier = read(CROSS / 'selected-hard-series.json')
    reference = LEDGER / selection['player']
    assert file_hash(reference / 'features.json') == earlier['feature_sha256']
    profile = OUT / 'player'
    profile.mkdir(exist_ok=True)
    features = read(reference / 'features.json')
    assert file_hash(CROSS / 'coaching/system.txt') == design['system_sha256']
    assert file_hash(CROSS / 'defender-momentum/model.json') == design['movement_estimate_sha256']
    features['defend_wide_delivery'] = dict(
        **design['forecast'], system=(CROSS / 'coaching/system.txt').read_text(),
        approach_model=read(CROSS / 'defender-momentum/model.json'))
    frozen_json(profile / 'features.json', features)
    for name in ('sampler-checkpoint.txt', 'tactics.txt'):
        if not (profile / name).exists():
            shutil.copyfile(reference / name, profile / name)
        assert file_hash(reference / name) == file_hash(profile / name)
    frozen_json(OUT / 'comparison-player.json', dict(reference=selection['player'],
        reference_sha256=earlier['feature_sha256'], challenger_sha256=file_hash(profile / 'features.json')))
    run_paired_study(OUT,design,profile,reference,earlier,'defend_wide_delivery','coached_cross',
        'Protect the lane on crosses with projected defensive movement')


def run_paired_study(out,design,profile,reference,earlier,tag,cohort_name,title):
    results = {}
    for group in ('screen', 'confirmation'):
        result = stage(group, design[group], root=out, participant=profile, incumbent=reference,
                       tag_name=tag)
        results[group] = result
        if not result['passed']:
            break
    qualified = len(results) == 2 and all(r['passed'] for r in results.values())
    player, arm = (profile, 'challenger') if qualified else (reference, 'current')
    digest = file_hash(player / 'features.json')
    cohorts = {} if qualified else dict(earlier['cohorts'])
    for group, result in results.items():
        scores = {p['seed']: p[arm] for p in result['pairs']}
        cohorts[cohort_name + '_' + group] = verified_fixtures(out, group, arm, digest, scores)
    games = [r for cohort in cohorts.values() for r in cohort]
    assert len(games) == len({p['seed'] for p in games})
    totals = score_totals([p['score'] for p in games])
    series_file = out / 'selected-hard-series.json'
    save(series_file, dict(feature_sha256=digest, fixtures=len(games), totals=totals, cohorts=cohorts))
    selection = read(LEDGER / 'selection.json')
    assert (LEDGER / selection['player']).resolve() in (reference.resolve(), player.resolve())
    report = str((out / 'decision.json').relative_to(LEDGER))
    if qualified:
        selection.update(selected=title,
            player=str(player.relative_to(LEDGER)), prior_player=str(reference.relative_to(LEDGER)),
            paired_report=report, feature_sha256=digest,
            reason='Met the paired clean-win and goal criteria on two independent forty-match hard cohorts.')
    selection.update(verified_recent_fixture_series=str(series_file.relative_to(LEDGER)),
                     latest_hard_iteration=report)
    save(LEDGER / 'selection.json', selection)
    result = dict(qualified=qualified, stages={g:r['totals'] for g,r in results.items()}, selected=totals)
    save(out / 'decision.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
