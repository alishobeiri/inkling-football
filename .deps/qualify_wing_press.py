"""Pair the learned before-cross choice with the selected player on fresh hard games."""
from random import Random
import shutil
import sys

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from play_crowded_warning import read
from probe_pressure_before_cross import OUT as STUDY
from qualify_coached_delivery import OUT as COACHED,run_paired_study
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT,file_hash
from study_second_defender import LEDGER

OUT=STUDY/'full-hard-matches'


def design():
    OUT.mkdir(exist_ok=True)
    manifest=OUT/'fixtures.json'
    if not manifest.exists():
        used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
        for reserved in (COACHED/'design.json',STUDY.parent/'paired-fixtures.json'):
            value=read(reserved)
            used.update(s for g in ('screen','confirmation') for block in value[g] for s in block)
        rng=Random('call pressure before their winger releases the ball')
        seeds=[]
        while len(seeds)<80:
            s=rng.randrange(30_000_000,1_900_000_000)
            if s not in used and s%2==len(seeds)%2:
                seeds.append(s)
                used.add(s)
        frozen_json(manifest,dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],
            confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])],
            reference='The hard player selected after the coached cross-defense trial.',
            method='Compare the winner with the same player given a separate before-release pressing decision, and release when six ticks elapse or the winger loses the ball. Inkling chooses every start and release. Require no fewer wins, clean wins or goal difference, no extra goals conceded, and more clean wins or fewer concessions on each independent forty.'))
    return read(manifest)


def main():
    plan=design()
    if '--design' in sys.argv:return
    if (OUT/'decision.json').exists():return
    wait(COACHED/'decision.json')
    earlier=read(COACHED/'selected-hard-series.json')
    selection=read(LEDGER/'selection.json')
    reference=LEDGER/selection['player']
    assert file_hash(reference/'features.json')==earlier['feature_sha256']
    if '--baseline' in sys.argv:
        play('screen','current',reference,plan['screen'],OUT)
        return
    wait(STUDY/'transfer.json')
    config=read(STUDY/'model.json')
    coach=STUDY/'coaching/system.txt'
    wait(coach)
    profile=OUT/'player'
    profile.mkdir(exist_ok=True)
    features=read(reference/'features.json')
    features['wide_carrier_pressure']=dict(system=coach.read_text(),**config)
    frozen_json(profile/'features.json',features)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (profile/name).is_file():shutil.copyfile(reference/name,profile/name)
        assert file_hash(profile/name)==file_hash(reference/name)
    frozen_json(OUT/'comparison-player.json',dict(reference=selection['player'],
        reference_sha256=earlier['feature_sha256'],challenger_sha256=file_hash(profile/'features.json'),
        coached_system_sha256=file_hash(coach)))
    run_paired_study(OUT,plan,profile,reference,earlier,'wide_carrier_pressure','wide_carrier_press',
        'Judge whether to press the winger before the delivery')


if __name__=='__main__':
    main()
