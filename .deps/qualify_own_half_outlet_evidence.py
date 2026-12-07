"""Test five-second pass probabilities and the last requested kick on fresh hard games."""
import shutil

from compare_clean_defenses import frozen_json
from play_crowded_warning import read
from qualify_coached_delivery import run_paired_study
from qualify_hard_demonstration_read import OUT as PREVIOUS, fresh_blocks
from qualify_inkling import file_hash
from replay_outlet_options_on_fresh_games import OUT as PROBE, model
from study_second_defender import LEDGER

OUT = PROBE / 'full-hard-matches'


def main():
    if (OUT/'decision.json').is_file():
        return
    OUT.mkdir(exist_ok=True)
    design = OUT/'design.json'
    if not design.exists():
        blocks=fresh_blocks('a calibrated pass outlet or the pending kick in our half', [PREVIOUS/'design.json'])
        context=dict(read(PREVIOUS/'design.json')['context'], own_half_pass_review=model())
        frozen_json(design,dict(**blocks,context=context,
            method='Show the promoted player the usual action and a high-confidence alternative only in open play in our half, with a pass among those buttons. Include either measured five-second pass risks and possible recipients or time since its most recent pass request. All other actions follow the promoted player. Verify both hard full-match cohorts.'))
    plan=read(design)
    earlier=read(PREVIOUS/'selected-hard-series.json')
    selection=read(LEDGER/'selection.json')
    reference=LEDGER/selection['player']
    assert file_hash(reference/'features.json')==earlier['feature_sha256']
    profile=OUT/'player'
    profile.mkdir(exist_ok=True)
    features=read(reference/'features.json')
    assert 'hard_game_read' not in features
    features['hard_game_read']=plan['context']
    frozen_json(profile/'features.json',features)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (profile/name).is_file():
            shutil.copyfile(reference/name,profile/name)
        assert file_hash(reference/name)==file_hash(profile/name)
    frozen_json(OUT/'comparison-player.json', dict(reference=selection['player'],
        reference_sha256=earlier['feature_sha256'],challenger_sha256=file_hash(profile/'features.json')))
    run_paired_study(OUT,plan,profile,reference,earlier,'hard_game_read','own_half_outlet_evidence',
                    'Show pass risk and the pending kick in our half')


if __name__=='__main__':
    main()
