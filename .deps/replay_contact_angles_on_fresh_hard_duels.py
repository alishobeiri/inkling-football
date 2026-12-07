"""Collect both native actions on ordinary close duels of the selected Hard player."""
from pathlib import Path
import sys

from compare_clean_defenses import frozen_json
from hard_evals import identity
from match_store import save
from play_crowded_warning import read
from qualify_measured_defensive_outcomes import OUT as LATEST
from replay_outlet_options_on_fresh_games import replay_menus
from replay_slide_at_a_close_concession import measure
from test_a_reachable_standing_or_sliding_challenge import cases,OUT as TRAIN,STUDY
from test_counterattack_outlet_context import run_phase

OUT=TRAIN/'direction-of-the-tackle'


def folders():
    return {phase:[root/f'{stage}-{i}'/'current' for i in (1,2)] for phase,root,stage in
            [('validation',STUDY,'confirmation'),('test',LATEST,'screen')]}


def prepare():
    OUT.mkdir(exist_ok=True)
    splits=folders()
    seen={s for b in read(STUDY/'design.json')['screen'] for s in b}
    comparable=None
    groups={}
    for phase,fs in splits.items():
        groups[phase]=[]
        for f in fs:
            profile=identity(f)
            if comparable is None:
                comparable=profile
            assert comparable==profile
            seeds=sorted(r['seed'] for r in read(f/'verified-decisions.json') if r['verified_decisions']==3001)
            assert len(seeds)==20 and not seen.intersection(seeds)
            seen.update(seeds);groups[phase].append(seeds)
    frozen_json(OUT/'design.json',dict(groups=groups,profile=comparable,method=(
        'Keep the same two native controls, reach and front/side eligibility and outcome-blind within-fixture '
        'selection as the original 70 ordinary tackle replays. The two independent validation sets use '
        'the selected player, with its normal reacting policy for the next eight seconds. Replay every '
        'button sequence independently. Test two new two-order descriptions against the original standing '
        'move and the original two-order tackle prompt. The first describes held direction, rival motion '
        'and who is in the path to the ball. The other additionally supplies measured standing and sliding '
        'outcomes for twelve similar training duels, excluding the evaluated seed. For either description '
        'to advance require at least three slides, no extra concessions, no worse goal difference or '
        'extra home free kicks, penalties or dismissals versus the standing policy, and either fewer goals '
        'conceded or more stable regains without extra box entries on each independent set. Use first '
        'validation set to select at most one description, preferring lower GA, more regains, fewer '
        'free kicks, then the simpler description. The second set confirms only that selection.')))
    return splits


def main():
    splits=prepare()
    for phase,fs in splits.items():
        result=run_phase(phase,fs,__file__,OUT)
        assert all(len(r['arms'])==2 for r in result)
        save(OUT/(phase+'-coverage.json'),dict(positions=len(result),matches=len({r['seed'] for r in result})))
        print(phase,len(result),flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(),measure,diagnostic_buttons=dict(slide='t'))
    else:
        main()
