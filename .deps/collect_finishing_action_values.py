"""Collect finishing action values on two Hard fixture groups outside the public evaluation."""
from pathlib import Path
from random import Random
import sys

from compare_clean_defenses import frozen_json
from hard_evals import DEVELOPMENT, TRIALS, identity
from hard_finishing_evals import TASK, outcome, situation
from match_store import save
from play_crowded_warning import read
from replay_contact_angles_on_fresh_hard_duels import folders
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import run_phase

OUT=TRIALS/'finishing-action-values'


def cases(game):
    ticks=list(range(0,len(game['decisions'])-79))
    Random(game['seed']+670442).shuffle(ticks)
    selected=[]
    for t in ticks:
        if any(abs(t-r[0])<80 for r in selected):
            continue
        case=situation(game,t)
        if case is None:
            continue
        selected.append((t,TASK,'','',case))
        if len(selected)==2:
            break
    return sorted(selected)


def main():
    OUT.mkdir(exist_ok=True)
    used=set(s for block in DEVELOPMENT for s in block)
    groups={label:fs for label,fs in zip(('fit','validation'),folders().values(),strict=True)}
    plan={}
    for label,fs in groups.items():
        plan[label]=[]
        for folder in fs:
            assert identity(folder)==identity(TRIALS/'outcome-counts-v1/players/current')
            seeds=sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)
            assert len(seeds)==20 and not used.intersection(seeds)
            used.update(seeds)
            plan[label].append(dict(path=str(folder),seeds=seeds))
    frozen_json(OUT/'fixtures.json',dict(groups=plan,method='Two additional groups of forty distinct selected-player Hard '
        'matches outside the public finishing exam. Select at most two ordinary nonoverlapping eight-second opportunities '
        'per match by the same field and action criteria. Play all displayed buttons, independently verifying the '
        'native futures. Fit a regularized action scoring estimate on the first group. Test its predictions '
        'and action choices on the second without refitting. The public exam remains separate.'))
    for group,fs in groups.items():
        records=run_phase(group,fs,__file__,OUT)
        save(OUT/(group+'-coverage.json'),dict(cases=len(records),matches=len({r['seed'] for r in records}),
                                             branches=sum(len(r['arms']) for r in records)))
        print(group,len(records),flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(),outcome,
                     diagnostic_buttons=lambda tag:{k:k for k in tag['options']})
    else:
        main()
