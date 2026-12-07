"""Test the selected running-distance wording from kickoff only after it transfers in replay."""
import shutil
from time import sleep

from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from qualify_central_carry_cover import OUT as CARRY
from qualify_coached_delivery import run_paired_study
from qualify_first_defender_at_loss import OUT as DEFENDER
from qualify_hard_demonstration_read import fresh_blocks
from qualify_inkling import file_hash
from qualify_own_half_outlet_evidence import OUT as PASS
from qualify_settled_outlet_risk import OUT as BOTH
from study_second_defender import LEDGER
from test_defender_running_start import OUT as REPLAYS

OUT = REPLAYS/'full-hard-matches'


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'decision.json').exists():
        return
    if not (OUT/'design.json').exists():
        plan=fresh_blocks('actual defender movement and reachable distances at an own-half loss',
            [study/'design.json' for study in (DEFENDER,PASS,BOTH,CARRY)])
        frozen_json(OUT/'design.json',dict(**plan,method=(
            'Test the chosen running-distance wording only if it improves eight-second behavior on '
            'all three replay sets. Compare one change to the actual then-selected player on each '
            'pair of forty new hard fixtures, after the central-carry comparison has finished. '
            'Apply the same clean-win promotion criteria independently to both sets.')))
    while not (REPLAYS/'decision.json').is_file():
        sleep(12)
    replay=read(REPLAYS/'decision.json')
    if not replay['advance']:
        save(OUT/'decision.json',dict(qualified=False,full_matches_played=False,
             reason='The chosen turnover wording did not reproduce its defensive benefit on every replay set.'))
        return
    assert replay['wording']=='distances'
    while not (CARRY/'decision.json').is_file():
        sleep(12)
    selection=read(LEDGER/'selection.json')
    ref=LEDGER/selection['player']
    series=read(LEDGER/selection['verified_recent_fixture_series'])
    assert file_hash(ref/'features.json')==series['feature_sha256']
    features=read(ref/'features.json')
    assert features['first_defender_at_loss']==read(DEFENDER/'player/features.json')['first_defender_at_loss']
    features['first_defender_at_loss']['wording']='distances'
    profile=OUT/'player'
    profile.mkdir(exist_ok=True)
    frozen_json(profile/'features.json',features)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (profile/name).exists():
            shutil.copyfile(ref/name,profile/name)
        assert file_hash(profile/name)==file_hash(ref/name)
    frozen_json(OUT/'comparison-player.json',dict(reference=selection['player'],
        reference_sha256=series['feature_sha256'],challenger_sha256=file_hash(profile/'features.json')))
    run_paired_study(OUT,read(OUT/'design.json'),profile,ref,series,'first_defender_at_loss',
        'turnover_running_distance','Show the defender’s momentum and reachable routes at a turnover')


if __name__=='__main__':
    main()
