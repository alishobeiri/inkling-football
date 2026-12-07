"""Play hard matches with an early central-carry warning if its recovery benefit repeats."""
import shutil
from time import sleep

from coach_central_carry import OUT as COACH
from compare_clean_defenses import frozen_json
from hard_defense_rl import SYSTEM
from match_store import save
from play_crowded_warning import read
from qualify_coached_delivery import run_paired_study
from qualify_first_defender_at_loss import OUT as DEFENSE
from qualify_hard_demonstration_read import fresh_blocks, OUT as EARLIER
from qualify_inkling import file_hash
from qualify_own_half_outlet_evidence import OUT as PASS
from qualify_settled_outlet_risk import OUT as OUTLET
from replay_central_carry_cover import OUT as REPLAY
from study_second_defender import LEDGER

OUT=REPLAY.parent/'full-hard-matches'


def group(path,key):
    while not path.exists() or key not in read(path):
        sleep(12)
    return read(path)[key]


def value(v):
    return (-v['goals_against'],v['goals_for']-v['goals_against'],v['stable_regain_by_8s'],-v['box_before_regain'])


def improves(reference,proposed):
    return (proposed['goals_against']<=reference['goals_against'] and
            proposed['goals_for']-proposed['goals_against']>=reference['goals_for']-reference['goals_against'] and
            (proposed['goals_against']<reference['goals_against'] or
             proposed['stable_regain_by_8s']>reference['stable_regain_by_8s']))


def compare(phase,base):
    ordinary=group(REPLAY/'results.json',phase)['all']['arms']
    coached=group(COACH/'results.json',phase)['arms']
    assert value(ordinary['usual'])==value(coached['usual'])
    assert value(ordinary['valued'])==value(coached['uncoached'])
    return {base:ordinary[base], 'astra':coached['astra'], 'fable':coached['fable']},ordinary['usual']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'decision.json').exists():
        return
    design=OUT/'design.json'
    if not design.exists():
        fixtures=fresh_blocks('cover the goal route during a central carry before the defender catches up',
                              [p/'design.json' for p in (EARLIER,PASS,DEFENSE,OUTLET)])
        frozen_json(design,dict(**fixtures,method=(
            'Select the base wording on the development replays by minimizing concessions, then maximizing '
            'goal difference and stable regains, then minimizing box entries. Compare this base and the '
            'two frozen coach instructions on the second forty. Pick by the same order among options '
            'with no extra concessions, no worse goal difference and fewer conceded or more regains. '
            'Require that chosen prompt to meet those criteria again on the third, prospective forty. '
            'If it does, test after the defensive and outlet full-match studies have finished. Use the actual '
            'selected profile at that point. Apply the same two independent forty-fixture clean-win gates.')))
    dev=group(REPLAY/'results.json','development')['all']['arms']
    base=max(('basic','valued'),key=lambda k:value(dev[k]))
    candidates,usual=compare('replication',base)
    good=[k for k,v in candidates.items() if improves(usual,v)]
    chosen=max(good,key=lambda k:value(candidates[k])) if good else None
    ranking={k:list(value(v)) for k,v in candidates.items()}
    ranking['usual']=list(value(usual))
    frozen_json(OUT/'replay-choice.json',dict(base=base,chosen=chosen,
                development_improves=improves(dev['usual'],dev[base]),replication=ranking))
    if chosen is None:
        save(OUT/'decision.json',dict(qualified=False,full_matches_played=False,reason='No option passed replication.'))
        return
    candidates,usual=compare('prospective',base)
    if not improves(usual,candidates[chosen]):
        save(OUT/'decision.json',dict(qualified=False,full_matches_played=False,chosen=chosen,
             reason='The selected instruction did not transfer to the prospective replays.'))
        return
    while not all((p/'decision.json').exists() for p in (DEFENSE,OUTLET)):
        sleep(12)
    selected=read(LEDGER/'selection.json')
    ref=LEDGER/selected['player']
    previous=read(LEDGER/selected['verified_recent_fixture_series'])
    assert file_hash(ref/'features.json')==previous['feature_sha256']
    profile=OUT/'player'
    profile.mkdir(exist_ok=True)
    features=read(ref/'features.json')
    assert 'central_carry_cover' not in features and features['passing_target_comparison']['hard_defense_rl_system']==SYSTEM
    advice=(COACH/(chosen+'.txt')).read_text().strip() if chosen in ('astra','fable') else ''
    features['central_carry_cover']=dict(system=SYSTEM,wording='plain' if chosen=='basic' else 'detailed',advice=advice)
    frozen_json(profile/'features.json',features)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (profile/name).exists():
            shutil.copyfile(ref/name,profile/name)
        assert file_hash(ref/name)==file_hash(profile/name)
    frozen_json(OUT/'comparison-player.json',dict(reference=selected['player'],reference_sha256=previous['feature_sha256'],
                challenger_sha256=file_hash(profile/'features.json')))
    run_paired_study(OUT,read(design),profile,ref,previous,'central_carry_cover','early_central_carry',
                     'Recover inside or hand off when a central carrier gets away')


if __name__=='__main__':
    main()
