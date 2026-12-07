"""Hold the real first turnover action fixed and test a single subsequent defensive read."""
from pathlib import Path
from random import Random
import sys

from compare_clean_defenses import frozen_json
from hard_defense_rl import SYSTEM
from match_store import save
from measure_first_defender_action_values import OUT as BUTTONS, MATCHES
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_inkling import file_hash
from replay_early_midfield_cover import arm_totals, matched_records
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import displayed_keys
from turnover_followthrough import AGE, menu

OUT=MATCHES/'second-decision-with-the-same-carrier'


def cases(game):
    rows=game['decisions']
    candidates=[]
    for t,r in enumerate(rows[:-HORIZON]):
        if not (pair:=menu(rows,t,r['reply'])):
            continue
        plain,detailed,tag=pair
        assert rows[t-AGE]['reply']==tag['first_button']
        assert all(list(displayed_keys(x,prompt_keys(SYSTEM)))==tag['options'] for x in (plain,detailed))
        candidates.append((t,'same defender' if tag['first_actor']==tag['actor'] else 'handoff',plain,detailed,tag))
    Random(game['seed']+642955).shuffle(candidates)
    chosen=[]
    for c in candidates:
        if all(abs(c[0]-p[0])>=HORIZON for p in chosen):
            chosen.append(c)
        if len(chosen)==3:
            break
    return sorted(chosen)


def improves(base,new):
    return (new['changed']>=5 and new['goals_against']<=base['goals_against'] and
            new['goals_for']-new['goals_against']>=base['goals_for']-base['goals_against'] and
            (new['goals_against']<base['goals_against'] or
             (new['stable_regain_by_8s']>base['stable_regain_by_8s'] and new['box_before_regain']<=base['box_before_regain'])))


def main():
    OUT.mkdir(exist_ok=True)
    plans=read(BUTTONS/'design.json')
    groups={k:plans[k] for k in ('screen','confirmation','fresh')}
    frozen_json(OUT/'design.json',dict(groups=groups,feature_sha256=file_hash(MATCHES/'player/features.json'),method=(
        'Hold every native action fixed through 0.4 s after the selected defender’s actual first '
        'turnover choice. If the same rival still owns the ball, the game stayed live and @ is '
        'within 8 m, compare regular continuation, another plain defensive menu, and the same '
        'menu with the observed change in separation and goal-side position for the current shirt. '
        'Sample up to three nonoverlapping windows per game without using any future outcomes. '
        'Verify every state for eight seconds. Choose only on the first forty and require the '
        'same criteria of lower concessions or better stable regains without additional box '
        'entries, preserved goal difference and at least five action changes on each of the '
        'other two sets. No compulsory second switch or press.')))
    qualify_groups(OUT,__file__,groups)


def qualify_groups(output,script,groups):
    selected=None
    report={}
    for group,blocks in groups.items():
        records=matched_records(group,blocks,output,script)
        totals=arm_totals(records)
        if group=='screen':
            eligible=[k for k in ('basic','valued') if improves(totals['usual'],totals[k])]
            def rank(k):
                v=totals[k]
                return (-v['goals_against'],v['goals_for']-v['goals_against'],v['stable_regain_by_8s'],-v['box_before_regain'])
            selected=max(eligible,key=rank) if eligible else None
            frozen_json(output/'selection.json',dict(wording=selected))
        passed=bool(selected and improves(totals['usual'],totals[selected]))
        report[group]=dict(positions=len(records),arms=totals,chosen=selected,passed=passed)
        save(output/'results.json',report)
        print(group,report[group],flush=True)
        if not passed:
            break
    save(output/'decision.json',dict(advance=len(report)==3 and all(r['passed'] for r in report.values()),wording=selected))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcomes)
    else:
        main()
