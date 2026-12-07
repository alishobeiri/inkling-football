"""Let the single controlled defender compare two reachable movements before a possible shot."""
from collections import Counter
from functools import lru_cache
from math import dist
from pathlib import Path
from random import Random
import sys

from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from learn_which_post_the_hard_striker_targets import OLD,OUT as STUDY,old_model
from match_store import save
from phase_controls import prompt_keys
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from qualify_unranked_defender_options import OUT as MATCHES
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import MENU_SUFFIX,displayed_keys
from shooting_lane import eligible,features,metres,predictions
from short_pass_projection import projected,UNIT
from test_counterattack_outlet_context import run_phase

OUT=STUDY/'step-across-the-shot-line'
SYSTEM=('You control @ and defend the left goal. If the shooter is within reach you can challenge. '
        'If a teammate can reach the ball first, cover the shot behind them. Compare where each '
        'movement takes you and choose one displayed button.'+MENU_SUFFIX)


@lru_cache(maxsize=1)
def threshold():
    return read(OLD)['config']['threshold']


def segment_gap(p,shooter,end):
    dx,dy=end[0]-shooter[0],end[1]-shooter[1]
    span=max(.01,dist(shooter,end))
    # Block between the shooter and goal, leaving the keeper's last two metres to the keeper.
    along=((p[0]-shooter[0])*dx+(p[1]-shooter[1])*dy)/span
    along=max(min(1.2,span*.2),min(max(.8,span-2),along))
    return dist(p,(shooter[0]+along*dx/span,shooter[1]+along*dy/span))


def menu(g,t):
    r=g['decisions'][t]
    s=r['state']
    orig=r['reply']
    if not s['active'] or s['score'][1] or orig not in (*UNIT,'r','R','5') or not eligible(s):
        return
    n=s['active'];rival=s['possession'][1]
    me=metres(s['ours'][n]);ball=metres(s['ball'])
    if dist(me,ball)>12 or ball[0]+54.4>30:
        return
    likelihood,estimate=predictions(features(s),old_model())
    gy=max(-3.66,min(3.66,float(estimate)))*(1 if ball[1]>=0 else -1)
    if likelihood<threshold() or abs(gy)<1.:
        return
    origin=projected(s,'theirs',rival,3)
    post=(-54.4,gy)
    helpers=[projected(s,'ours',j,3) for j,on in enumerate(s['ours_active']) if on and j not in (n,0)]
    if min(segment_gap(p,origin,post) for p in helpers)<1.:
        return
    model=g['features']['defend_wide_delivery']['approach_model']
    ends={}
    for k in dict.fromkeys((orig,*UNIT)):
        delta=displacement(s,k,3,model)
        if delta is not None:
            end=(me[0]+delta[0],me[1]+delta[1])
            if -54.4<end[0] and abs(end[1])<34:
                ends[k]=end
    if orig not in ends or len(ends)<2:
        return
    best=min(ends,key=lambda k:(segment_gap(ends[k],origin,post),dist(ends[k],origin),k))
    if best==orig or segment_gap(ends[best],origin,post)+.45>segment_gap(ends[orig],origin,post):
        return
    closest,helper=min((dist(p,origin),j) for j,on in enumerate(s['ours_active']) if on and j not in (n,0)
                       for p in [projected(s,'ours',j,3)])
    head=(f"Their #{rival} has the ball {54.4+ball[0]:.0f} m from goal and may shoot. "
          f"@ #{n} is {dist(me,ball):.1f} m from the ball. Our other closest outfielder #{helper} "
          f"is projected {closest:.1f} m from the shooter in 0.3 s. ")
    def texts(target,fact):
        parts=[]
        for key in (orig,best):
            action='continue current motion' if key=='5' else KEY_TO_ACTION[key].replace('_',' ')
            parts.append(f"{key}={action}. If held for 0.3 s, {segment_gap(ends[key],origin,target):.1f} m "
                         f"from the blocking line, {dist(ends[key],origin):.1f} m from their player")
        return [head+fact+' | '.join(order) for order in (parts,parts[::-1])]
    label='upper' if gy<0 else 'lower'
    aim=texts(post,f"If they shoot, estimated aim {abs(gy):.1f} m toward the {label} post from centre. ")
    centre=texts((-54.4,0),'Compare coverage of a shot toward the centre. ')
    assert all(set(displayed_keys(q,prompt_keys(SYSTEM)))=={orig,best} for q in aim+centre)
    return t,'shot line',*aim,dict(options=[orig,best],block=best,
                                  comparison_prompts={f'centre{i}':(SYSTEM,q) for i,q in enumerate(centre)})


def cases(g):
    ticks=list(range(0,len(g['decisions'])-HORIZON,2))
    Random(g['seed']+358420).shuffle(ticks)
    chosen=[]
    for t in ticks:
        if all(abs(t-item[0])>=HORIZON for item in chosen) and (item:=menu(g,t)):
            chosen.append(item)
            if len(chosen)==2:
                break
    return sorted(chosen)


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(MATCHES/'design.json')
    scores=read(STUDY/'results.json')['scores']
    assert all(scores[k]['arms']['older_model']['mae']<scores[k]['arms']['centre']['mae'] for k in ('screen','confirmation'))
    frozen_json(OUT/'design.json',dict(system=SYSTEM,screen=plan['screen'],confirmation=plan['confirmation'],
        method=('On ordinary threatened possessions before our first concession, use the independently trained '
                'existing shot forecast, verified on Hard, and compare the usual move with a reachable step '
                'across the estimated shooting line. Require an open lane, visible advance warning and a '
                'useful change in position. Compare a goal-centre description and a predicted-aim description '
                'using identical options in both orders. Preserve usual on disagreement and compare all native '
                'eight-second continuations. Require four or more changed actions, no fewer goals scored or '
                'more conceded than usual or centre, and fewer goals conceded or more stable regains without '
                'extra box entries versus usual on both sets. Report incremental effect of showing the aim.')))
    report={}
    for phase in ('screen','confirmation'):
        folders=[MATCHES/f'{phase}-{i}'/'challenger' for i in (1,2)]
        for f,seeds in zip(folders,plan[phase],strict=True):
            assert sorted(r['seed'] for r in read(f/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
        rs=run_phase(phase,folders,__file__,OUT)
        totals={k:Counter() for k in ('usual','aim','centre','always_block')}
        changes=incremental=0
        for r in rs:
            p=r['choices']
            aim=p['basic'] if p['basic']==p['valued'] else p['usual']
            centre=p['centre0'] if p['centre0']==p['centre1'] else p['usual']
            changes+=aim!=p['usual']
            incremental+=aim!=centre
            for key,k in [('usual',p['usual']),('aim',aim),('centre',centre),('always_block',p['block'])]:
                totals[key].update(r['arms'][k]['outcomes'])
        a,b,c=totals['usual'],totals['aim'],totals['centre']
        passed=bool(changes>=4 and all(b['goals_for']>=ref['goals_for'] and b['goals_against']<=ref['goals_against'] for ref in (a,c))
                    and (b['goals_against']<a['goals_against'] or
                         (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['box_before_regain']<=a['box_before_regain'])))
        report[phase]=dict(positions=len(rs),changes=changes,different_from_centre=incremental,totals=totals,passed=passed)
        save(OUT/'results.json',report)
        print(phase,len(rs),changes,incremental,a['goals_against'],b['goals_against'],passed,flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(advance=len(report)==2 and all(x['passed'] for x in report.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcomes,
                     extra_buttons=lambda tag:dict(block=tag['block']))
    else:
        main()
