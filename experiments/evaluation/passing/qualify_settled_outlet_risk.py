"""Test symmetric pass-and-carry value in full hard matches if the matched replay gain repeats."""
import shutil
from time import sleep

from compare_clean_defenses import frozen_json
from learn_settled_outlet_risk import OUT as FIT
from match_store import save
from play_crowded_warning import read
from qualify_coached_delivery import run_paired_study
from qualify_first_defender_at_loss import OUT as DEFENSE
from qualify_hard_demonstration_read import fresh_blocks,OUT as OLDER
from qualify_inkling import file_hash
from qualify_own_half_outlet_evidence import OUT as PRIOR_PASS
from replay_settled_outlet_risk import OUT as REPLAY
from study_second_defender import LEDGER

OUT=FIT/'full-hard-matches'


def better(reference,new):
    ga=reference['goals_against']-new['goals_against']
    gd=new['goals_for']-reference['goals_for']+ga
    retention=reference['settled_home_loss']-new['settled_home_loss']
    return ga>=0 and gd>=0 and retention>=0 and (ga>0 or gd>0 or retention>0)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'decision.json').is_file():
        return
    design=OUT/'design.json'
    if not design.is_file():
        fresh=fresh_blocks('equal risk and controlled-progress forecasts for a fresh pass or carry',
                           [OLDER/'design.json',PRIOR_PASS/'design.json',DEFENSE/'design.json'])
        frozen_json(design,dict(**fresh,model_sha256=file_hash(FIT/'model.json'),
            method='Use only fresh own-half opportunities with a supported pair of buttons. Skip pending '
            'requests. Show both options using exactly the same probability model and wording as the reactive '
            'replays. On each replay group separately require at least as favorable goal difference, no more '
            'goals conceded and no more settled losses than both the ordinary player and the pass-only menu, '
            'with one strict improvement against each. Take the selected player after the defensive trial as '
            'the full-game comparator. Retain the usual two independent forty-fixture qualification criteria.'))
    while not (REPLAY/'results.json').exists() or 'repeat' not in read(REPLAY/'results.json'):
        sleep(10)
    groups=read(REPLAY/'results.json')
    stage={}
    for name in ('first','repeat'):
        r=groups[name]['arms']
        stage[name]={reference:better(r[reference],r['valued']) for reference in ('usual','basic')}
    passed=all(all(v.values()) for v in stage.values())
    frozen_json(OUT/'replay-selection.json',dict(advance=passed,groups=stage))
    if not passed:
        save(OUT/'decision.json',dict(qualified=False,full_matches_played=False,
             reason='The matched improvement did not replicate against both comparisons.',replays=stage))
        return
    while not (DEFENSE/'decision.json').exists():
        sleep(10)
    selection=read(LEDGER/'selection.json')
    previous=read(DEFENSE/'selected-hard-series.json')
    reference=LEDGER/selection['player']
    assert file_hash(reference/'features.json')==previous['feature_sha256']
    assert not read(PRIOR_PASS/'decision.json')['qualified']
    features=read(reference/'features.json')
    assert 'hard_game_read' not in features
    plan=read(design)
    assert file_hash(FIT/'model.json')==plan['model_sha256']
    features['hard_game_read']=dict(read(PRIOR_PASS/'design.json')['context'],settled_outlet_risk=read(FIT/'model.json'))
    profile=OUT/'player'
    profile.mkdir(exist_ok=True)
    frozen_json(profile/'features.json',features)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (profile/name).is_file():
            shutil.copyfile(reference/name,profile/name)
        assert file_hash(reference/name)==file_hash(profile/name)
    frozen_json(OUT/'comparison-player.json',dict(reference=selection['player'],reference_sha256=previous['feature_sha256'],
                challenger_sha256=file_hash(profile/'features.json')))
    run_paired_study(OUT,plan,profile,reference,previous,'hard_game_read','symmetric_outlet_risk',
                     'Compare settled-turnover risk for a pass and a carry')


if __name__=='__main__':
    main()
