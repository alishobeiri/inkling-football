"""Compare a learned hard-game alternative with the incumbent on fresh full matches."""
from random import Random
import shutil
import sys

from bootstrap_support_role import wait
from collect_hard_context_examples import OUT as STUDY
from compare_clean_defenses import frozen_json
from hard_demonstration_read import SYSTEM
from play_crowded_warning import read
from qualify_coached_delivery import OUT as COACHED, run_paired_study
from qualify_inkling import ROOT, file_hash
from qualify_wing_press import OUT as PRESSURE
from study_second_defender import LEDGER

OUT = STUDY / 'full-hard-matches'


def design():
    OUT.mkdir(exist_ok=True)
    path = OUT / 'design.json'
    if path.exists():
        return read(path)
    blocks = fresh_blocks('hard opponents, contextual action alternatives from hard-match demonstrations')
    frozen_json(path, dict(**blocks,
        context=dict(read(STUDY / 'model.json'), system=SYSTEM, interval=5, cooldown=10, margin=1.5),
        reference='The selected player after the coached cross-defense study.',
        criteria='On each independent forty, require at least as many wins and clean wins, at least as high a goal difference, no additional goals conceded, and strictly more clean wins or fewer goals conceded. Verify every state and hosted action from kickoff.'))
    return read(path)


def fresh_blocks(study, additional=()):
    used = {int(p.stem[6:]) for p in (ROOT / 'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
    for reserved in (COACHED / 'design.json', COACHED.parent / 'paired-fixtures.json', PRESSURE / 'fixtures.json', *additional):
        plan = read(reserved)
        used.update(seed for phase in ('screen','confirmation') for block in plan[phase] for seed in block)
    rng = Random(study)
    seeds = []
    while len(seeds) < 80:
        seed = rng.randrange(30_000_000,1_900_000_000)
        if seed not in used and seed % 2 == len(seeds) % 2:
            used.add(seed)
            seeds.append(seed)
    return dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])], confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])])


def main():
    plan = design()
    if '--design' in sys.argv or (OUT / 'decision.json').exists():
        return
    wait(COACHED / 'decision.json')
    earlier = read(COACHED / 'selected-hard-series.json')
    selection = read(LEDGER / 'selection.json')
    reference = LEDGER / selection['player']
    assert file_hash(reference / 'features.json') == earlier['feature_sha256']
    profile = OUT / 'player'
    profile.mkdir(exist_ok=True)
    features = read(reference / 'features.json')
    features['hard_game_read'] = plan['context']
    frozen_json(profile / 'features.json', features)
    for name in ('sampler-checkpoint.txt', 'tactics.txt'):
        if not (profile / name).exists():
            shutil.copyfile(reference / name, profile / name)
        assert file_hash(reference / name) == file_hash(profile / name)
    frozen_json(OUT / 'comparison-player.json', dict(reference=selection['player'],
        reference_sha256=earlier['feature_sha256'], challenger_sha256=file_hash(profile / 'features.json')))
    run_paired_study(OUT, plan, profile, reference, earlier, 'hard_game_read', 'hard_demonstration',
                     'Compare the usual action with a strong option learned on hard matches')


if __name__ == '__main__':
    main()
