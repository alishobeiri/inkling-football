"""Check the native tackle when neither available movement prevented a goal in a replay."""
from collections import Counter
from math import dist
from pathlib import Path
from time import sleep
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from match_store import save
from phase_controls import keys_for,options
from play_crowded_warning import read
from qualify_unranked_defender_options import OUT as STUDY
from replay_available_moves_before_a_first_goal import OUT as TWO
from replay_first_defender_at_loss import outcomes
from replay_outlet_options_on_fresh_games import replay_menus
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player

OUT=TWO/'native-slide-in-the-close-duel'


def measure(states,initial):
    result=outcomes(states,initial)
    previous=initial
    set_plays=Counter()
    for s in states:
        if s['mode']!=previous['mode'] and s['ball'][0]<0 and s['mode'] in ('free_kick','penalty'):
            set_plays[s['mode']]+=1
        previous=s
    result.update(own_half_free_kicks=set_plays['free_kick'],own_half_penalties=set_plays['penalty'],
                  our_dismissals=max(0,sum(initial['ours_active'])-sum(states[-1]['ours_active'])))
    return result


def engine(path,phase):
    events=read(TWO/'results.json')[phase]['events']
    example=next(r for r in events if r['seed']==int(path.stem[6:]))
    def cases(g):
        t=example['tick']
        row=g['decisions'][t]
        s=row['state']
        assert keys_for(*options(g['features']))['t']=='sliding'
        if row['reply']=='t' or dist(metres(s['ours'][s['active']]),metres(s['ball']))>3.2 or s['ball'][2]>.8:
            return
        yield t,'close duel','','',dict(options=[row['reply'],'t'])
    replay_menus(path,phase,OUT,cases,(),measure,diagnostic_buttons=dict(slide='t'))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method=(
        'Look only at the previously identified goals still conceded after either movement button. If the ball '
        'is within 3.2 m and under 0.8 high at that same decision, also simulate the legal native slide once. '
        'Follow with the same responding Inkling. Compare score, stable regains, all free-kick/penalty restarts '
        'in our half, and dismissals through eight seconds. This outcome-selected diagnostic cannot establish '
        'whether slides improve play on ordinary opportunities.')))
    report={}
    for phase in ('screen','confirmation'):
        if phase=='confirmation' and not read(STUDY/'screen.json')['passed']:
            break
        while not (TWO/'results.json').exists() or phase not in read(TWO/'results.json'):
            sleep(6)
        earlier=read(TWO/'results.json')[phase]['events']
        selected={r['seed'] for r in earlier if r['alternative']['goals_against'] and r['usual']['goals_against']}
        paths=[p for p in STUDY.glob(phase+'-*/challenger/match-*.json') if int(p.stem[6:]) in selected]
        assert len(paths)==len(selected)
        records=[]
        if paths:
            cache=cached_player(paths[0].parent)
            try:
                records=collect(paths,phase,cache,OUT,__file__)
            finally:
                cache.db.close()
                for specialist in cache.specialists.values():
                    specialist.db.close()
        totals={k:Counter() for k in ('usual','slide')}
        for r in records:
            for arm,c in totals.items():
                o=r['arms'][r['choices'][arm]]['outcomes']
                c.update({k:o[k] for k in ('goals_against','goals_for','stable_regain_by_8s','own_half_free_kicks',
                                           'own_half_penalties','our_dismissals')})
        report[phase]=dict(still_conceded=len(selected),reachable=len(records),totals=totals)
        save(OUT/'results.json',report)
        print(phase,report[phase],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
