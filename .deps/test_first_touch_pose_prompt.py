"""Ask Inkling which first action to take with the controlled player's observed body pose."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import ctypes
from math import acos,degrees,exp
from pathlib import Path
import sys

from bootstrap_support_role import wait
from collect_first_touch_action_values import OUT as BANK,sources
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from first_touch_danger import log_odds
from first_touch_kick import cues
from first_touch_lanes import offer
from match_store import load_match,save
from measure_first_touch_kick_window import OUT as PHYSICAL,PHASES,observe,phase
from pass_delivery_value import routes
from play_crowded_warning import read
from probe_incoming_receiver_policy import starts
from sampling_protocol import MENU_SUFFIX,displayed_keys
from phase_controls import options, keys_for
from test_counterattack_outlet_context import cached_player

OUT=PHYSICAL/'inkling-reads-the-pose'
SYSTEM=('You control @ and attack right. On this first touch, read what the player’s body is doing. '
        'A pass button during a challenge can be interrupted before the foot reaches the ball. '
        'Compare that with carrying into space. Leave yourself a way to advance. Choose one button.'+MENU_SUFFIX)


def gather(job):
    p,group=job
    dest=OUT/group/p.name
    if dest.exists():return read(dest)
    api=observe()
    from football_loop import state
    game=load_match(p);rs=game['decisions'];seed=game['seed']
    cut=read(PHYSICAL/'kick-estimate/models.json')['models']['pose']
    cases=starts(rs,seed,{},offer,False)
    values=[]
    with simulator_slot():
        env,keys,ids=setup(game,p)
        try:
            api.football_audit_reset_pose();raw=env.reset()[0];cursor=0
            for t,(plain,tag) in cases:
                for row in rs[cursor:t]:raw=env.step(ids[row['action']])[0][0]
                cursor=t;s=rs[t]['state'];assert state(raw,12,game['features'])==s
                n,frame=phase(api,s['active']);head=tag['options'][0]
                h,rest=plain.split(head+'=',1)
                parts=(head+'='+rest).split(' | ');passes=routes(s)
                rates={}
                for i,k in enumerate(tag['options']):
                    assert parts[i].startswith(k+'=')
                    if k not in ('p','l') or k not in passes:continue
                    angle=(ctypes.c_float*3)()
                    assert api.football_audit_pose(0,s['active'],passes[k]['shirt'],angle)
                    x=cues(rs,t,k)+[float(n==j) for j in (1,2,3,11,12,13)]+[min(60,frame)/20,angle[0]]
                    chance=1/(1+exp(-log_odds(x,cut)))
                    rates[k]=round(chance,5)
                    facing=degrees(acos(max(-1.,min(1.,angle[0]))))
                    parts[i]+=f", body faces {facing:.0f} degrees from this receiver; estimated chance of the requested kick {chance:.0%}"
                text=h+f"@ is {PHASES[n]} now. "+' | '.join(parts)
                assert list(displayed_keys(text,keys_for(*options(game['features']))))==tag['options']
                values.append(dict(seed=seed,tick=t,motion=PHASES[n],frame=frame,context=text,tag=tag,chances=rates))
        finally:api.football_audit_reset_pose();env.close()
    save(dest,values);return values


def assess(group):
    wait(BANK/(group+'.json'))
    prompts=[r for f in (OUT/group).glob('match-*.json') for r in read(f)]
    picks={(r['seed'],r['tick']):r['chosen'] for r in read(OUT/(group+'-choices.json'))}
    totals={k:Counter() for k in ('current','pose')}
    by_motion={}
    for row in prompts:
        case=next(r for r in read(BANK/group/f"seed-{row['seed']}.json")['records'] if r['tick']==row['tick'])
        assert case['tag']==row['tag']
        original=case['tag']['original'];chosen=picks[(row['seed'],row['tick'])]
        m=by_motion.setdefault(row['motion'],Counter());m.update(n=1,changed=chosen!=original,pass_chosen=chosen in ('p','l'))
        for name,k in [('current',original),('pose',chosen)]:
            a=case['arms'][k]
            totals[name].update(changed=k!=original,gf=a['gf'],ga=a['ga'],advanced=a['advanced'],lost=a['own_half_loss'],
                                safe_outlet=a['outlet'] and not a['own_half_loss'])
    a,b=totals.values()
    return dict(positions=len(prompts),totals=totals,motion=by_motion,qualified=bool(b['changed']>=12 and
                b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga'] and (b['gf']>a['gf'] or b['ga']<a['ga'])))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method='Keep the exact original first-touch alternatives and order. Show the controlled player’s current visible animation and facing relative to the possible receiver, plus an independently trained estimate of whether the requested ground-pass kick will occur. Query the same hosted Inkling sampler. Look up the resulting native fifteen-second trajectory for its actual chosen button. No later simulation data enters the prompt. Require no extra concessions and preserved goal difference with a strict goal improvement against the ordinary player in both held fixture groups.'))
    paths=sources()
    for group,ps in paths.items():
        (OUT/group).mkdir(exist_ok=True)
        if sys.argv[1:]==['--observe']:
            with ProcessPoolExecutor(2) as pool:rows=[r for batch in pool.map(gather,[(p,group) for p in ps]) for r in batch]
            frozen_json(OUT/(group+'-poses.json'),dict(matches=len(ps),positions=len(rows)))
            continue
        wait(OUT/(group+'-poses.json'))
        rows=[r for p in ps for r in read(OUT/group/p.name)]
        cache=cached_player(ps[0].parent)
        def choose(row):
            k=cache.choose(row['context'],SYSTEM)
            assert k in row['tag']['options']
            return dict(seed=row['seed'],tick=row['tick'],chosen=k)
        try:
            with ThreadPoolExecutor(6) as pool:picks=list(pool.map(choose,rows))
        finally:
            cache.db.close()
            for participant in cache.specialists.values():participant.db.close()
        frozen_json(OUT/(group+'-choices.json'),picks)
        print(group,len(rows),'choices frozen',flush=True)
    if sys.argv[1:]==['--observe']:return
    results={}
    for group in paths:
        results[group]=assess(group)
        save(OUT/(group+'.json'),results[group]);print(group,results[group]['totals'],flush=True)
    save(OUT/'decision.json',dict(qualified=all(results[k]['qualified'] for k in ('check','repeat')),groups=results))


if __name__=='__main__':main()
