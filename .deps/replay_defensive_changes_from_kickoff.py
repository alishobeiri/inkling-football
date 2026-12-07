"""Measure the effect of every changed defensive button encountered during the paired full matches."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from match_store import load_match, save
from play_crowded_warning import read
from qualify_unranked_defender_options import OUT as STUDY
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player

OUT=STUDY/'effect-of-every-changed-defensive-button'
METRICS=('goals_for','goals_against','stable_regain_by_8s','box_before_regain')


def changes(game):
    rows=game['decisions']
    for t,row in enumerate(rows):
        tag=row.get('unranked_defender_options')
        if not tag or row['reply']==tag['original']:
            continue
        assert tag['votes']==[row['reply']]*2
        assert not any(r.get('unranked_defender_options') for r in rows[t+1:t+HORIZON])
        yield t,row,tag


def openings(game):
    for t,row,tag in changes(game):
        if t+HORIZON>=len(game['decisions']):
            continue
        yield t,'consensus changed the button','','',dict(options=[row['reply'],tag['original']],original=tag['original'])


def trace(phase):
    plan=read(STUDY/'design.json')[phase]
    counts=defaultdict(lambda:{k:Counter() for k in ('original','new')})
    positions=[]
    ignored=0
    for i,seeds in enumerate(plan,1):
        label=f'{phase}-{i}'
        folder=STUDY/label/'challenger'
        (OUT/label).mkdir(exist_ok=True)
        while not (folder/'verified-decisions.json').is_file():
            sleep(8)
        assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
        files=[folder/f'match-{seed}.json' for seed in seeds]
        cache=cached_player(folder)
        try:
            collected=collect(files,label,cache,OUT,__file__)
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        by_state={(r['seed'],r['tick']):r for r in collected}
        used=0
        for path in files:
            game=load_match(path)
            for ordinal,(tick,row,tag) in enumerate(changes(game),1):
                if tick+HORIZON>=len(game['decisions']):
                    ignored+=1
                    continue
                r=by_state[game['seed'],tick]
                used+=1
                p=r['choices']
                assert p['usual']==row['reply'] and p['original']==tag['original']
                assert r['arms'][p['usual']]['buttons']==''.join(z['reply'] for z in game['decisions'][tick:tick+HORIZON])
                s=row['state']
                n=s['active']
                ball=metres(s['ball'])
                behind=metres(s['ours'][n])[0]>ball[0]
                groups=['all','first change' if ordinal==1 else 'later change',
                        'level' if s['score'][0]==s['score'][1] else 'leading' if s['score'][0]>s['score'][1] else 'trailing',
                        'trailing the ball' if behind else 'goal-side',
                        'within 28m of goal line' if ball[0]+54.4<=28 else 'farther from goal line']
                outcome={}
                for mode,key in [('original',p['original']),('new',p['usual'])]:
                    outcome[mode]={m:r['arms'][key]['outcomes'][m] for m in METRICS}
                    for name in groups:
                        counts[name][mode].update(outcome[mode])
                        counts[name][mode]['opportunities']+=1
                positions.append(dict(seed=game['seed'],tick=tick,original=p['original'],selected=p['usual'],
                                      goal_depth_m=ball[0]+54.4,shirt=n,groups=groups[1:],outcomes=outcome))
        assert used==len(collected)
    return dict(matches=sum(map(len,plan)),positions=len(positions),right_censored=ignored,totals=counts,changes=positions)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(seeds=read(STUDY/'design.json'),method=(
        'Use every changed action from the candidate’s verified complete Hard games with eight seconds left. '
        'Restore the native game at that exact tick; compare actual unanimous choice with its displaced usual '
        'button while keeping the cue and cooldown fixed. Follow both with the same reacting Inkling player. '
        'Independently replay both resulting native button sequences. The ordinary-choice arm below is a single '
        'intervention in an otherwise unchanged candidate game. Include first and later changes, reporting '
        'their 8 s goals, stable regains, box entry before regain and complete-window coverage.')))
    report={}
    for group in ('screen','confirmation'):
        if group=='confirmation':
            while not (STUDY/'screen.json').is_file():
                sleep(8)
            if not read(STUDY/'screen.json')['passed']:
                break
        report[group]=trace(group)
        save(OUT/'results.json',report)
        print(group,report[group]['positions'],report[group]['totals']['all'],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,openings,(),outcomes,
                     diagnostic_buttons=lambda tag:dict(original=tag['original']))
    else:
        main()
