"""Compare the replay-qualified turnover checkpoint from kickoff in two new hard fixture sets."""
import shutil
from time import sleep

from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from qualify_central_carry_cover import OUT as CARRY
from qualify_coached_delivery import run_paired_study
from qualify_hard_demonstration_read import fresh_blocks
from qualify_inkling import file_hash
from qualify_own_half_outlet_evidence import OUT as PASS
from qualify_settled_outlet_risk import OUT as BOTH
from qualify_turnover_running_start import OUT as PREVIOUS
from train_turnover_action_returns import OUT as REPLAYS, MATCHES, LEDGER, SYSTEM

OUT=REPLAYS/'full-hard-matches'


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'decision.json').is_file():
        return
    if not (OUT/'design.json').is_file():
        plan=fresh_blocks('first defensive button at a home turnover with a trained Inkling specialist',
            [d/'design.json' for d in (MATCHES,PASS,BOTH,CARRY,PREVIOUS)])
        frozen_json(OUT/'design.json',dict(**plan,method=(
            'Play from kickoff only if the selected Tinker epoch passes both replay comparisons. '
            'Change the first-defender wording and weights to the version trained and served on '
            'the replay sets. Compare the complete player with the then-selected reference. '
            'Require the established paired clean-win, win, goal-difference and goals-against '
            'criteria separately in two groups of forty completely new hard fixtures.')))
    while not (REPLAYS/'decision.json').is_file():
        sleep(10)
    replay=read(REPLAYS/'decision.json')
    if not replay['advance']:
        save(OUT/'decision.json',dict(qualified=False,full_matches_played=False,
            reason='The trained turnover policy did not improve both held-out replay sets.'))
        return
    while not (PREVIOUS/'decision.json').is_file():
        sleep(10)
    selection=read(LEDGER/'selection.json')
    ref=LEDGER/selection['player']
    series=read(LEDGER/selection['verified_recent_fixture_series'])
    assert file_hash(ref/'features.json')==series['feature_sha256']
    features=read(ref/'features.json')
    candidate=read(REPLAYS/(replay['epoch']+'.json'))['sampler']
    trained_reference=read(MATCHES/'player/features.json')
    assert features['passing_target_comparison']['hard_defense_rl']==trained_reference['passing_target_comparison']['hard_defense_rl']
    settings=features['first_defender_at_loss']
    assert settings['system']==trained_reference['first_defender_at_loss']['system'] and 'sampler' not in settings
    settings.update(wording='plain',sampler=candidate,system=SYSTEM)
    profile=OUT/'player'
    profile.mkdir(exist_ok=True)
    frozen_json(profile/'features.json',features)
    for filename in ('tactics.txt','sampler-checkpoint.txt'):
        if not (profile/filename).exists():
            shutil.copyfile(ref/filename,profile/filename)
        assert file_hash(ref/filename)==file_hash(profile/filename)
    frozen_json(OUT/'comparison-player.json',dict(reference=selection['player'],
        reference_sha256=series['feature_sha256'],challenger_sha256=file_hash(profile/'features.json')))
    run_paired_study(OUT,read(OUT/'design.json'),profile,ref,series,'first_defender_at_loss',
        'rl_first_turnover','Train Inkling’s first response to an own-half turnover on native outcomes')


if __name__=='__main__':
    main()
