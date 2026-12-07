"""Compare Inkling's first defensive button at a dangerous loss on full hard fixtures."""
import shutil
from time import sleep

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from first_defender_at_loss import SYSTEM
from play_crowded_warning import read
from qualify_coached_delivery import run_paired_study
from qualify_hard_demonstration_read import OUT as PREVIOUS, fresh_blocks
from qualify_inkling import file_hash
from qualify_own_half_outlet_evidence import OUT as PARENT
from replay_first_defender_at_loss import PROBE
from study_second_defender import LEDGER

OUT = PROBE.parent / 'full-hard-matches'


def improvement(usual, candidate):
    return (usual['goals_against'] - candidate['goals_against'],
            candidate['stable_regain_by_8s'] - usual['stable_regain_by_8s'],
            usual['box_before_regain'] - candidate['box_before_regain'])


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'decision.json').exists():
        return
    design = OUT/'design.json'
    if not design.exists():
        blocks = fresh_blocks('the first defensive action after a dangerous turnover',
                              [PREVIOUS/'design.json', PARENT/'design.json'])
        frozen_json(design, dict(**blocks, method=(
            'Choose the wording on the development replays by eight-second goals prevented, then regains, '
            'then box entries prevented. Require some improvement and no additional goals against on the '
            'independent replay set as well. Test that single wording from kickoff against the currently '
            'selected player. Promote only by the existing full-match rules on two fresh sets of forty.')))
    result = PROBE/'results.json'
    while not result.exists() or 'repeat' not in read(result):
        sleep(10)
    replays = read(result)
    gains = {arm: {group: list(improvement(record['arms']['usual'], record['arms'][arm]))
                    for group, record in replays.items()} for arm in ('basic', 'valued')}
    choice = max(gains, key=lambda arm: gains[arm]['development'])
    qualified = all(delta > [0, 0, 0] for delta in gains[choice].values())
    frozen_json(OUT/'replay-selection.json', dict(chosen=choice, gains=gains, advance=qualified))
    if not qualified:
        return
    wait(PARENT/'decision.json')
    earlier = read(PARENT/'selected-hard-series.json')
    selection = read(LEDGER/'selection.json')
    reference = LEDGER/selection['player']
    assert file_hash(reference/'features.json') == earlier['feature_sha256']
    profile = OUT/'player'
    profile.mkdir(exist_ok=True)
    features = read(reference/'features.json')
    assert features['passing_target_comparison']['hard_defense_rl_system'] == SYSTEM
    features['first_defender_at_loss'] = dict(system=SYSTEM, wording={'basic':'plain','valued':'shaped'}[choice])
    frozen_json(profile/'features.json', features)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (profile/name).exists():
            shutil.copyfile(reference/name, profile/name)
        assert file_hash(reference/name) == file_hash(profile/name)
    frozen_json(OUT/'comparison-player.json', dict(reference=selection['player'],
                reference_sha256=earlier['feature_sha256'], challenger_sha256=file_hash(profile/'features.json')))
    run_paired_study(OUT, read(design), profile, reference, earlier, 'first_defender_at_loss',
                     'first_defender_after_loss', 'Choose the nearest defensive response to an own-half turnover')


if __name__ == '__main__':
    main()
