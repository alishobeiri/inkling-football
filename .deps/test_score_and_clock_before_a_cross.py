"""Does giving the winger the score and clock improve which proposed crosses Inkling actually plays?"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist

from central_runner_cross import targets
from compare_clean_defenses import frozen_json
from match_store import load_match,save
from measure_first_defender_action_values import MATCHES,FRESH
from phase_controls import prompt_keys
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from sampling_protocol import displayed_keys,MENU_SUFFIX
from shot_preparation import metres
from test_central_runner_from_the_wing import OUT as CROSS
from test_counterattack_outlet_context import cached_player

OUT=CROSS/'game-situation-before-crossing'
SYSTEM=('Attack the right goal. Judge whether this pass from the wing gives a teammate a good chance to shoot. '
        'Consider the risk of a counterattack if the pass is cut out. When protecting a lead late, keeping '
        'the ball matters more. Choose the displayed button.'+MENU_SUFFIX)
METRICS=('goals_for','goals_against','central_control','teammate_receipt','their_possession_ticks')


def texts(s,t,old,cross):
    n=s['active']
    ball=metres(s['ball'])
    room=min(dist(ball,metres(q)) for q,on in zip(s['theirs'],s['theirs_active']) if on)
    routes=targets(s)
    assert cross in routes
    desc={}
    for key in (old,cross):
        if key in routes:
            f=routes[key]
            action='lofted cross' if key=='h' else 'short ground pass'
            desc[key]=(f"{key}={action} toward #{f['shirt']} ({f['role']}), {f['depth']:.0f} m from their "
                       f"goal line, {f['width']:.0f} m wide, {f['onside']:.1f} m onside, nearest defender "
                       f"about {f['space']:.1f} m from reception")
            if key=='p':
                desc[key]+=f", clearance along the ground route {f['lane']:.1f} m"
        else:
            action='continue current movement' if key=='5' else KEY_TO_ACTION[key].replace('_',' ')
            desc[key]=f'{key}={action}'
    intro=(f"@ #{n} faces infield on the wing, {54.4-ball[0]:.0f} m from their goal line. "
           f"The closest opponent is {room:.1f} m from @. ")
    minutes,seconds=divmod(round(t*1.8),60)
    score=f"Score {s['score'][0]}–{s['score'][1]} to our team at {minutes}:{seconds:02d} of 90. "
    if s['score'][0]==s['score'][1]:
        score=f"Level at {s['score'][0]}–{s['score'][1]}, {minutes}:{seconds:02d} of 90. "
    orders=[sorted(desc),sorted(desc,reverse=True)]
    plain=[intro+' | '.join(desc[k] for k in order) for order in orders]
    match=[score+q for q in plain]
    assert all(list(displayed_keys(q,prompt_keys(SYSTEM)))==order for qs in (plain,match) for q,order in zip(qs,orders))
    return plain,match


def assess(group,blocks):
    output=OUT/group
    output.mkdir(exist_ok=True)
    cache=cached_player(MATCHES/'player')
    def run(job):
        i,seed=job
        dest=output/f'seed-{seed}.json'
        if dest.exists():
            return read(dest)
        d=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
        rs=read(CROSS/group/f'seed-{seed}.json')['records']
        result=[]
        if rs:
            game=load_match(d/f'match-{seed}.json')
            for r in rs:
                t=r['tick'];s=game['decisions'][t]['state']
                old,cross=r['choices']['usual'],r['choices']['valued']
                picks=dict(usual=old,cross=cross,blind=cross,score=cross)
                votes={}
                if old!=cross:
                    for arm,briefs in zip(('blind','score'),texts(s,t,old,cross),strict=True):
                        vote=[cache.choose(q,SYSTEM) for q in briefs]
                        assert all(k in (old,cross) for k in vote)
                        picks[arm]=vote[0] if vote[0]==vote[1] else cross
                        votes[arm]=vote
                result.append(dict(tick=t,score=s['score'],picks=picks,votes=votes,
                    outcomes={arm:{k:r['arms'][button]['outcomes'][k] for k in METRICS} for arm,button in picks.items()}))
        frozen_json(dest,result)
        return result
    try:
        with ThreadPoolExecutor(4) as pool:
            rows=[r for records in pool.map(run,[(i,s) for i,b in enumerate(blocks,1) for s in b]) for r in records]
    finally:
        cache.db.close()
        for v in cache.specialists.values():
            v.db.close()
    totals={k:Counter() for k in ('usual','cross','blind','score')}
    for r in rows:
        for arm,c in totals.items():
            c.update(r['outcomes'][arm])
    changed=sum(r['picks']['score']!=r['picks']['blind'] for r in rows)
    a,b=totals['cross'],totals['score']
    safe=all(b['goals_for']>=c['goals_for'] and b['goals_against']<=c['goals_against'] for c in (a,totals['blind']))
    passed=bool(changed>=2 and safe and (b['goals_for']>a['goals_for'] or b['goals_against']<a['goals_against'] or
                (b['their_possession_ticks']<a['their_possession_ticks'] and b['central_control']>=a['central_control'])))
    return dict(positions=len(rows),proposed=sum(r['picks']['cross']!=r['picks']['usual'] for r in rows),
                changed_by_score=changed,totals=totals,passed=passed)


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(CROSS/'design.json')['groups']
    frozen_json(OUT/'design.json',dict(groups=groups,method=(
        'On every previously sampled wing opportunity on these three sets, only reconsider an actual previously '
        'proposed pass that differs from the usual action. Compare usual movement, the previous crossing policy, '
        'two-order reconsideration with receiver, lane, pressure and current buttons, and identical reconsideration '
        'with the truthful score and clock. Retain the original crossing recommendation if orders disagree. All '
        'actual options have verified native outcomes. Require two changes due to score/clock, preserved goals '
        'for and against versus both crossing comparators, and a better score or less opponent possession with '
        'as many central receipts as the crossing prompt on each set before testing any change from kickoff.')))
    result={}
    for group,blocks in groups.items():
        result[group]=assess(group,blocks)
        save(OUT/'results.json',result)
        print(group,result[group]['changed_by_score'],result[group]['passed'],flush=True)
        if not result[group]['passed']:
            break
    save(OUT/'decision.json',dict(advance=len(result)==3 and all(v['passed'] for v in result.values())))


if __name__=='__main__':
    main()
