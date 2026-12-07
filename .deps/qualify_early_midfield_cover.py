"""Evaluate midfield cover from kickoff after its improvement survives three replay sets."""
import shutil
from time import sleep

from compare_clean_defenses import frozen_json
from hard_defense_rl import SYSTEM
from match_store import save
from play_crowded_warning import read
from qualify_central_carry_cover import OUT as CARRY
from qualify_coached_delivery import run_paired_study
from qualify_hard_demonstration_read import fresh_blocks
from qualify_inkling import file_hash
from qualify_own_half_outlet_evidence import OUT as PASS
from qualify_settled_outlet_risk import OUT as BOTH
from qualify_trained_turnover_returns import OUT as PREVIOUS
from qualify_turnover_running_start import OUT as RUNNING
from replay_early_midfield_cover import OUT as REPLAY, MATCHES
from study_second_defender import LEDGER

OUT=REPLAY/'full-hard-matches'


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'decision.json').is_file():
        return
    if not (OUT/'design.json').is_file():
        blocks=fresh_blocks('early midfield cover at an unscreened central carry',
            [s/'design.json' for s in (MATCHES,PASS,BOTH,CARRY,RUNNING,PREVIOUS)])
        frozen_json(OUT/'design.json',dict(**blocks,method=(
            'Test the locked midfield-cover menu from kickoff only after three matched replay sets. '
            'Compare the two complete players on the same new hard fixtures and independently verify '
            'the actions. Apply the original clean-win, win, concession and goal-difference criteria '
            'separately to two sets of forty.')))
    while not (REPLAY/'decision.json').exists():
        sleep(10)
    replay=read(REPLAY/'decision.json')
    if not replay['advance']:
        save(OUT/'decision.json',dict(qualified=False,full_matches_played=False,
            reason='Midfield cover did not reproduce its defensive improvement on every replay set.'))
        return
    while not (PREVIOUS/'decision.json').exists():
        sleep(10)
    selection=read(LEDGER/'selection.json')
    ref=LEDGER/selection['player']; series=read(LEDGER/selection['verified_recent_fixture_series'])
    assert file_hash(ref/'features.json')==series['feature_sha256']
    profile=OUT/'player'
    profile.mkdir(exist_ok=True)
    features=read(ref/'features.json')
    assert 'long_carry_screen' not in features
    features['long_carry_screen']=dict(system=SYSTEM,wording=replay['wording'])
    frozen_json(profile/'features.json',features)
    for name in ('tactics.txt','sampler-checkpoint.txt'):
        if not (profile/name).exists():
            shutil.copyfile(ref/name,profile/name)
        assert file_hash(ref/name)==file_hash(profile/name)
    frozen_json(OUT/'comparison-player.json',dict(reference=selection['player'],
        reference_sha256=series['feature_sha256'],challenger_sha256=file_hash(profile/'features.json')))
    run_paired_study(OUT,read(OUT/'design.json'),profile,ref,series,'long_carry_screen',
        'early_midfield_screen','Offer the controlled midfielder or back an early choice against an unscreened central carry')


if __name__=='__main__':
    main()
