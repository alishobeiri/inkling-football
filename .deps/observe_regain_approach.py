"""Read the defenders' approach and body motion before every own-half regain in the new full games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_counterattack_exposure import OUT
from match_store import load_match, save
from measure_first_touch_kick_window import PHASES, observe, phase
from play_counterattack_assignment import INITIAL
from play_crowded_warning import read
from shot_preparation import metres


def regains(game):
    rows = game['decisions']
    last, previous = None, None
    starts = []
    for t,row in enumerate(rows):
        s = row['state']
        if s['mode'] != 'normal' or s['score'] != previous:
            last = None
        previous = s['score']
        if s['mode'] != 'normal':
            continue
        side, n = s['possession']
        if side == -1:
            continue
        if last == 1 and side == 0 and s['ball'][0] < 0 and t >= 3:
            starts.append((t, n))
        last = side
    return starts


def describe(path):
    from_path = OUT / 'regain-approach' / path.name
    if from_path.exists():
        return read(from_path)
    api = observe()
    from football_loop import state
    game = load_match(path)
    rows = game['decisions']
    goals = [g for g in read(OUT/'fresh-concession-origins.json')['events'] if g['seed'] == game['seed']]
    starts = regains(game)
    wanted = {}
    for t, n in starts:
        for age in (-3, 0):
            wanted.setdefault(t+age, []).append((t, n, age))
    result = {t: dict(seed=game['seed'], tick=t, shirt=n) for t,n in starts}
    with simulator_slot():
        env, keys, ids = setup(game,path)
        try:
            api.football_audit_reset_pose()
            raw = env.reset()[0]
            for tick, row in enumerate(rows):
                s = row['state']
                if tick in wanted:
                    assert state(raw,12,game['features']) == s
                for t, n, age in wanted.get(tick, ()):
                    pos = metres(s['ours'][n])
                    ball = metres(s['ball'])
                    rival = min(dist(pos,metres(p)) for p,on in zip(s['theirs'],s['theirs_active']) if on)
                    where = 'approach' if age < 0 else 'contact'
                    result[t][where] = dict(active=s['active']==n, motion=PHASES[phase(api,n)[0]],
                            rival_distance=round(rival,2), ball_distance=round(dist(ball,pos),2),
                            goal_side=pos[0] <= ball[0], button=row['reply'])
                if tick >= max(wanted,default=0):
                    break
                raw = env.step(ids[row['action']])[0][0]
        finally:
            api.football_audit_reset_pose()
            env.close()
    for t, n in starts:
        s = rows[t]['state']
        end = t
        while end+1 < len(rows) and rows[end+1]['state']['possession']==[0,n] and rows[end+1]['state']['mode']=='normal' and rows[end+1]['state']['score']==s['score']:
            end += 1
        result[t].update(touch_ticks=end-t+1, linked_concession=any(
            g['origin']=='own_half_turnover' and t <= g['origin_tick'] <= end for g in goals))
        following = None
        for row in rows[end+1:]:
            z = row['state']
            if z['mode']!='normal' or z['score']!=s['score']:
                following='stoppage'
                break
            side, player = z['possession']
            if side!=-1:
                following = 'opponent' if side==1 else 'same' if player==n else 'teammate'
                break
        result[t]['next_possession'] = following
    values = list(result.values())
    save(from_path,values)
    return values


def main():
    paths = sorted(INITIAL.glob('screen-*/current/match-*.json'))
    assert len(paths) == 40
    (OUT/'regain-approach').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rs = [r for result in pool.map(describe,paths) for r in result]
    groups = {}
    for key,pred in [('all',lambda r:True),('tackling_early',lambda r:r['approach']['motion']=='challenging'),
                     ('tackling_at_contact',lambda r:r['contact']['motion']=='challenging'),
                     ('already_goal_side',lambda r:r['approach']['goal_side']),
                     ('not_goal_side',lambda r:not r['approach']['goal_side'])]:
        counts = Counter()
        for r in filter(pred,rs):
            quick=r['touch_ticks']<=5 and r['next_possession']=='opponent'
            counts.update(regains=1,lost_quickly=quick,direct_concession=r['linked_concession'],
                          active_before=r['approach']['active'],active_at_contact=r['contact']['active'])
        groups[key]=counts
    save(OUT/'regain-approach.json',groups)
    print(groups,flush=True)


def time_to_opponent():
    totals={}
    for path in sorted(INITIAL.glob('screen-*/current/match-*.json')):
        rs=load_match(path)['decisions']
        for r in read(OUT/'regain-approach'/path.name):
            if r['contact']['motion']!='challenging':
                continue
            counts=totals.setdefault('challenging', Counter())
            t=r['tick']
            counts['n']+=1
            if r['touch_ticks']>5 or r['next_possession']!='opponent':
                continue
            delay=next(j for j in range(r['touch_ticks'],len(rs)-t) if rs[t+j]['state']['possession'][0]==1)
            assert all(x['state']['mode']=='normal' and x['state']['score']==rs[t]['state']['score'] for x in rs[t:t+delay+1])
            counts['next_owner_opponent_after_brief_control']+=1
            counts['opponent_controls_within_five_ticks']+=delay<=5
    save(OUT/'regain-contact-timing.json',totals)
    print(totals)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--timing']:
        time_to_opponent()
    else:
        main()
