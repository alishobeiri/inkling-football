"""Test whether Inkling can keep a marked carrier from losing a pending pass before contact."""
from collections import Counter
from math import dist
from pathlib import Path
from random import Random
import sys

from compare_clean_defenses import frozen_json
from match_store import save
from outlet_windup import windup
from pass_release_routes import route
from passing_targets import held_key
from phase_controls import prompt_keys
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from qualify_unranked_defender_options import OUT as MATCHES
from replay_hard_game_choices import HORIZON, measures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import MENU_SUFFIX, displayed_keys
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from test_carrier_escape_lane import lanes
from test_counterattack_outlet_context import run_phase

OUT=MATCHES/'turn-under-pressure-before-pass-contact'
SYSTEM=('You are @ and attack right. Our player has asked for a pass and is still on the ball. '
        'If the defender can tackle first, a turn may protect the ball. If the kick is already in motion, '
        'turning may change its target. Choose one button to keep the ball or move it to a safe teammate.'+MENU_SUFFIX)


def chance(rows,t):
    s=rows[t]['state']
    n=s['active']
    original=rows[t]['reply']
    if not n or s['possession']!=[0,n] or s['mode']!='normal' or s['ball'][0]>=0 or s['score'][1]:
        return
    aim=held_key(s)
    if aim not in UNIT or original not in (aim,'p','h','l','5'):
        return
    me=metres(s['ours'][n])
    ball=metres(s['ball'])
    if dist(me,ball)>1.65 or s['ball'][2]>.55:
        return
    history=[]
    for r in reversed(rows[max(0,t-12):t]):
        z=r['state']
        if z['active']!=n or z['mode']!='normal' or z['score']!=s['score'] or z['possession']!=[0,n]:
            break
        history.append(r)
    kicks=[(i,r['reply']) for i,r in enumerate(history,1) if r['reply'] in 'phls']
    if not kicks or kicks[0][0]>5 or kicks[-1][0]<3 or any(k=='s' for _,k in kicks):
        return
    oldest,button=kicks[-1]
    if not windup([r['state'] for r in rows[t-oldest:t+1]],n):
        return
    gap,rival=min((dist(ball,metres(p)),j) for j,(p,on) in enumerate(zip(s['theirs'],s['theirs_active'])) if on)
    future=dist(projected(s,'ours',n,3),projected(s,'theirs',rival,3))
    if gap>4.5 or min(gap,future)>2.8:
        return
    paths=lanes(s,UNIT)
    if aim not in paths:
        return
    viable=[]
    for k,(room,first) in paths.items():
        if k==aim or first<.9 or room<paths[aim][0]+.7:
            continue
        outlet=route(s,k,button)
        if not outlet or outlet['offside'] or not outlet['shirt'] or (button=='h' and outlet['gain']<0):
            continue
        viable.append((room+min(4,outlet['lane'])*.30+min(6,outlet['room'])*.12,k,outlet))
    if not viable:
        return
    _,turn,other=max(viable,key=lambda x:(x[0],x[1]))
    same=route(s,aim,button)
    def target(r):
        if r is None:
            return 'target uncertain'
        return (f"toward #{r['shirt']}, defender {r['lane']:.1f} m from the passing lane, "
                f"{r['room']:.1f} m from receiver"+(', offside risk' if r['offside'] else ''))
    def name(k):
        return KEY_TO_ACTION[k].replace('_',' ')
    press='keep current movement' if original=='5' else name(original)
    a=f"{original}={press}. Held path has {paths[aim][0]:.1f} m of space. If the queued pass releases, {target(same)}"
    b=f"{turn}=turn {name(turn)}. This path has {paths[turn][0]:.1f} m of space. If the queued pass releases, {target(other)}"
    text=(f"@ #{n} still has the ball {54.4+ball[0]:.0f} m from our goal line. "
          f"You pressed {name(button)} {oldest/10:.1f} s ago. Their #{rival} is {gap:.1f} m from the ball. "
          f"At current speeds the two players will be {future:.1f} m apart in 0.3 s. ")
    texts=[text+' | '.join(order) for order in ((a,b),(b,a))]
    assert all(set(displayed_keys(q,prompt_keys(SYSTEM)))=={original,turn} for q in texts)
    return t,'repeated' if len(kicks)>1 else 'single',*texts,dict(options=[original,turn],turn=turn)


def cases(game):
    rows=game['decisions']
    ticks=list(range(3,len(rows)-HORIZON))
    Random(game['seed']+812490).shuffle(ticks)
    chosen=[]
    for t in ticks:
        if all(abs(x[0]-t)>=HORIZON for x in chosen) and (item:=chance(rows,t)):
            chosen.append(item)
            if len(chosen)==2:
                break
    return sorted(chosen)


def outcome(states,initial):
    result=measures(states,initial)
    n=initial['active']
    receiver=None
    consecutive=0
    lost=False
    for s in states[:30]:
        if s['mode']!='normal' or s['score']!=initial['score']:
            break
        side,who=s['possession']
        if side==1:
            lost=s['ball'][0]<0
            break
        if side==0 and who!=n:
            consecutive=consecutive+1 if who==receiver else 1
            receiver=who
            if consecutive>=3:
                break
        else:
            consecutive=0
            receiver=None
    result.update(clean_outlet=consecutive>=3,own_half_loss_before_outlet=lost)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(MATCHES/'design.json')
    frozen_json(OUT/'design.json',dict(system=SYSTEM,screen=plan['screen'],confirmation=plan['confirmation'],
        method=('Up to two randomly sampled disjoint ordinary incidents per full verified fixture. Only use '
                'current and preceding states for selection. Offer a turn only if the player remained on the ball '
                'after requesting a pass at least 0.3 s ago, under immediate pressure, with additional room and '
                'a plausible in-bounds outfield receiving target. Exclude a backward loft or an offside alternate. '
                'Ask hosted Inkling independently in both orders. Use the original button if the votes split. '
                'Replay both native controls, even if not selected. Require at least four changed decisions, '
                'no fewer goals scored, no extra goals conceded and no fewer clean outlets, with either fewer '
                'own-half losses before an outlet or fewer goals conceded in both sets.')))
    report={}
    for group in ('screen','confirmation'):
        folders=[MATCHES/f'{group}-{i}'/'challenger' for i in (1,2)]
        for folder,seeds in zip(folders,plan[group],strict=True):
            assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
        rows=run_phase(group,folders,__file__,OUT)
        totals={name:Counter() for name in ('usual','hosted','turn')}
        changes=0
        for r in rows:
            p=r['choices']
            chosen=p['basic'] if p['basic']==p['valued'] else p['usual']
            changes+=chosen!=p['usual']
            for name,k in (('usual',p['usual']),('hosted',chosen),('turn',p['turn'])):
                totals[name].update(r['arms'][k]['outcomes'])
        a,b=totals['usual'],totals['hosted']
        passed=bool(changes>=4 and b['goals_for']>=a['goals_for'] and b['goals_against']<=a['goals_against']
                    and b['clean_outlet']>=a['clean_outlet'] and
                    (b['own_half_loss_before_outlet']<a['own_half_loss_before_outlet'] or b['goals_against']<a['goals_against']))
        report[group]=dict(cases=len(rows),changes=changes,totals=totals,passed=passed)
        save(OUT/'results.json',report)
        print(group,report[group],flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(advance=len(report)==2 and all(r['passed'] for r in report.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(SYSTEM,SYSTEM),outcome,
                     extra_buttons=lambda tag:dict(turn=tag['turn']))
    else:
        main()
