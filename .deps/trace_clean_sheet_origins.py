"""Trace the whole possession before each hard-match goal, distinguishing fleeting recoveries."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_contested_first_touches import OUT, sources
from audit_hard_final_pass import describe
from match_store import load_match, save
from review_loft_concessions import origin
from shot_preparation import metres
from play_crowded_warning import read


def stable_origin(rows, goal, minimum):
    start_score = rows[goal - 1]['state']['score']
    end = goal - 1
    fleeting = []
    while end >= 0:
        s = rows[end]['state']
        if s['score'] != start_score or s['mode'] != 'normal':
            return dict(kind=s['mode'] if s['score'] == start_score else 'kickoff', tick=end, fleeting=fleeting)
        if s['possession'][0] != 0:
            end -= 1
            continue
        shirt = s['possession'][1]
        start = end
        while start and rows[start-1]['state']['mode'] == 'normal' and rows[start-1]['state']['score'] == start_score and rows[start-1]['state']['possession'][0] == 0:
            start -= 1
        duration = end - start + 1
        if duration >= minimum:
            x, y = metres(s['ball'])
            return dict(kind='own_half_turnover' if x < 0 else 'attacking_half_turnover', tick=end, shirt=shirt, start=start,
                        duration=duration, xy=[round(x, 1), round(y, 1)], controlled=s['active']==shirt,
                        action=rows[end]['action'], buttons=''.join(r['reply'] for r in rows[max(start, end-7):end+1]), fleeting=fleeting)
        fleeting.append(dict(t=end, len=duration, shirt=shirt, x=round(metres(s['ball'])[0],1)))
        end = start - 1
    return dict(kind='kickoff', tick=0, fleeting=fleeting)


def shot_sequence(game, trace):
    rows = game['decisions']
    tick = trace['tick']
    samples = []
    for offset in (30, 20, 15, 10, 5, 2):
        r = rows[max(0, tick-offset)]
        s = r['state']
        n = s['active']
        ball = metres(s['ball'])
        own = [(dist(metres(p), ball), j) for j,p in enumerate(s['ours']) if j and s['ours_active'][j]]
        gap, best = min(own)
        samples.append(dict(offset=offset, side=s['possession'][0], actor=n, ball=[round(float(z),1) for z in ball],
                            closest=best, nearest_gap=round(gap,1), actor_gap=round(dist(metres(s['ours'][n]),ball),1),
                            action=r['action']))
    return samples


def chain_origin(rows,goal):
    """Bridge loose frames between teammates and distinguish a deep kick from a deep loss."""
    score=rows[goal-1]['state']['score'];owner=None;spell=[]
    def result():
        shirts={rows[i]['state']['possession'][1] for i in spell}
        if owner!=0 or (len(spell)<5 and len(shirts)<2):
            return
        end=spell[0];state=rows[end]['state']
        first_opp=next((i for i in range(end+1,goal) if rows[i]['state']['possession'][0]==1),None)
        at=metres(rows[first_opp]['state']['ball']) if first_opp is not None else None
        return dict(kind='open_play',end=end,start=spell[-1],our_x=round(metres(state['ball'])[0],1),
                    our_ticks=len(spell),shirts=sorted(shirts),action=rows[end]['action'],
                    opponent_tick=first_opp,opponent_xy=[round(v,1) for v in at] if at else None)
    for i in range(goal-1,-1,-1):
        s=rows[i]['state']
        if s['score']!=score or s['mode']!='normal':
            return result() or dict(kind=s['mode'] if s['score']==score else 'kickoff')
        side=s['possession'][0]
        if side==-1:continue
        if side!=owner:
            if record:=result():return record
            owner=side;spell=[]
        spell.append(i)
    return result() or dict(kind='kickoff')


def analyze(path):
    g = load_match(path)
    rows = g['decisions'] + [dict(state=g['final_state'])]
    goals = []
    for idx, e in enumerate(describe(g)):
        t = e['tick']
        goals.append(dict(seed=g['seed'], tick=t, first=idx==0, score=rows[t-1]['state']['score'],
                          simple=origin(rows,t)['kind'], phases={n:stable_origin(rows,t,n) for n in (3,5,10)},
                          spells=e['spells'], defending=shot_sequence(g,e),chain=chain_origin(rows,t)))
    assert len(goals) == g['score'][1]
    return goals


def summarize(events):
    summary = {}
    for scope, cases in [('first', [e for e in events if e['first']]), ('all', events)]:
        c = dict(n=len(cases), simple=Counter(e['simple'] for e in cases), stable={}, final_attack=Counter())
        for minimum in (3,5,10):
            phases = [e['phases'][minimum] for e in cases]
            c['stable'][minimum] = dict(origins=Counter(p['kind'] for p in phases),
                goals_after_fleeting_control=sum(bool(p['fleeting']) for p in phases),
                own_half_last_actions=Counter(p['action'] for p in phases if p['kind']=='own_half_turnover'),
                locations=Counter(('defensive third' if p['xy'][0]<-18.13 else 'midfield') for p in phases if p['kind']=='own_half_turnover'))
        for e in cases:
            spells = e['spells']
            counts = c['final_attack']
            counts['with_opponent_control'] += bool(spells)
            counts['shooter_received_from_teammate'] += len(spells)>=2
            if spells:
                shot = spells[-1]
                counts['shooter_control_inside_box'] += shot['end'][0]<=-37.9 and abs(shot['end'][1])<=20.16
                counts['shooter_already_farther_than_5m_from_any_defender_on_first_control'] += shot['nearest']>5
            if len(spells)>=2:
                p, shot = spells[-2:]
                counts['pass_from_wide_to_centre_in_the_final_third'] += (p['end'][0]<-24 and abs(p['end'][1])>12 and
                    abs(p['end'][1])-abs(shot['start'][1])>4 and shot['start'][0]<-30)
        chains=[(e,e['chain']) for e in cases]
        from_own=[(e,p) for e,p in chains if p['kind']=='open_play' and p['our_x']<0]
        immediate=[(e,p) for e,p in from_own if p['opponent_xy'] and p['opponent_xy'][0]<0]
        c['team_possession_chains']=dict(origins=Counter(p['kind'] for e,p in chains),
            ended_in_our_half=len(from_own),also_received_by_opponents_in_our_half=len(immediate),
            scored_within_five_seconds_of_opponent_receipt=sum(e['tick']-p['opponent_tick']<=50 for e,p in immediate),
            final_our_action=Counter(p['action'] for e,p in immediate))
        summary[scope]=c
    return summary


def main():
    groups=sources()
    paths=sum(groups.values(),[])
    assert len(paths)==len({p.name for p in paths})==120
    with ProcessPoolExecutor(4) as pool:
        events=[e for goals in pool.map(analyze,paths) for e in goals]
    summary=summarize(events)
    save(OUT/'stable-possession-before-concessions.json',dict(fixtures=len(paths),method='Compare the last recorded own touch with the most recent uninterrupted open-play ownership of three, five or ten ticks. Stop at the preceding restart or score. Report possession origins as descriptive associations. Keep entire series, and examine first concession separately.',summary=summary,goals=events))
    print(summary, flush=True)


if __name__=='__main__':
    main()
