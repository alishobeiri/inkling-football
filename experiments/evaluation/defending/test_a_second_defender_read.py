"""Replay additional defensive reads inside the usual eight-second interval on ordinary Hard attacks."""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
import sys

from compare_clean_defenses import frozen_json
from hard_evals import TRIALS, identity, read
from match_store import save
from replay_contact_angles_on_fresh_hard_duels import folders as archived
from replay_first_defender_at_loss import outcomes
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import run_phase
from unranked_defender_options import menu, SYSTEM

TRIAL=TRIALS/'defender-trailing-ball-v1'
OUT=TRIAL/'second-defensive-read'
TAG='unranked_defender_options'
METRICS=('goals_for','goals_against','stable_regain_by_8s','box_before_regain','goal_before_regain')


def cases(game):
    rows=game['decisions']
    actual=TAG in game['features']
    prior=-100
    offered=False
    possible=[]
    for tick in range(0,len(rows)-79,8):
        r=rows[tick];s=r['state']
        if actual and r.get(TAG):
            prior=tick;offered=False
            continue
        if s['ours'][s['active']][0]<=s['ball'][0] or s['possession'][0]!=1 or s['mode']!='normal' or s['score'][1]:
            continue
        age=tick-prior
        if age<16 or (age<80 and offered) or (age>=80 and actual):
            continue
        opened=menu(game,tick,r['reply'])
        if not opened:
            continue
        if age>=80:
            prior=tick;offered=False
            continue
        offered=True
        texts,tag=opened
        prev=rows[prior]['state']
        phase='same duel' if (s['active'],s['possession'])==(prev['active'],prev['possession']) else 'new shirt'
        possible.append((tick,phase,texts[0],texts[1],tag))
    Random(82751+game['seed']).shuffle(possible)
    selected=[]
    for p in possible:
        if all(abs(p[0]-q[0])>=80 for q in selected):
            selected.append(p)
            if len(selected)==3:
                break
    return sorted(selected)


def summary(rs):
    counts={k:Counter() for k in ('usual','second')}
    changed=0
    for r in rs:
        choices=r['choices'];other=choices['basic'] if choices['basic']==choices['valued'] else choices['usual']
        changed+=other!=choices['usual']
        for arm,k in [('usual',choices['usual']),('second',other)]:
            counts[arm].update({m:r['arms'][k]['outcomes'][m] for m in METRICS})
    a,b=counts.values()
    good=(changed>=4 and b['goals_against']<=a['goals_against'] and
          b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against'] and
          (b['goals_against']<a['goals_against'] or
           (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['box_before_regain']<=a['box_before_regain'])))
    return dict(positions=len(rs),seeds=len({r['seed'] for r in rs}),changed=changed,totals=counts,passed=bool(good))


def main():
    OUT.mkdir(exist_ok=True)
    groups={'public':[TRIAL/f'screen-{i}'/'challenger' for i in (1,2)],'separate':archived()['test']}
    seen=set()
    for name,folders in groups.items():
        seeds={r['seed'] for f in folders for r in read(f/'verified-decisions.json') if r['verified_decisions']==3001}
        assert len(seeds)==40 and not seen.intersection(seeds)
        seen.update(seeds)
    frozen_json(OUT/'design.json',dict(info=(
        'At the first originally eligible trailing-defender menu between 1.6 and 7.9 seconds after a previous '
        'menu, ask the unchanged hosted checkpoint both button orders. Use its unanimous answer or the normal '
        'button on a split. Sample up to three disjoint positions per fixture without seeing outcomes, and '
        'play both actions through eight seconds with the original reacting policy. In the public forty the '
        'old menus really occurred. The separate forty use the deployed incumbent and reconstruct the original '
        'eight-second schedule without changing its recorded actions. Require four changes, no extra concessions '
        'or worse goal difference, plus fewer concessions or more stable regains without extra box entries '
        'on both groups. Test full matches separately to measure the effect of repeated decisions.'),
        profiles={k:identity(v[0]) for k,v in groups.items()}))
    results={}
    for phase,folders in groups.items():
        rs=run_phase(phase,folders,__file__,OUT)
        results[phase]=summary(rs)
        save(OUT/'results.json',results)
        print(phase,results[phase],flush=True)
        if not results[phase]['passed']:
            break
    save(OUT/'decision.json',dict(advance=len(results)==2 and all(r['passed'] for r in results.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcomes,
                     extra_buttons=lambda tag:{k:k for k in tag['options']})
    else:
        main()
