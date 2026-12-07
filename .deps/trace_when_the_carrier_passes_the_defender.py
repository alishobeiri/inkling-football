"""Trace what happened before a central carry first left the controlled outfielder behind."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_clean_sheet_entries import OUT as ENTRIES, groups
from match_store import load_match, save
from play_crowded_warning import read
from shot_preparation import metres

OUT = ENTRIES/'before-the-defender-is-beaten'


def trace(job):
    path, cases = job
    if not cases:
        return []
    rows = load_match(path)['decisions']
    results = []
    for event in cases:
        t = event['tick']
        s = rows[t]['state']
        carrier = event['carrier']
        start = t
        for i in range(t-1,max(-1,t-41),-1):
            v = rows[i]['state']
            if v['mode']!='normal' or v['score']!=s['score'] or v['possession'] not in ([1,carrier],[-1,-1]):
                break
            start=i
        controlled = [i for i in range(start,t+1) if rows[i]['state']['possession']==[1,carrier]]
        prior=rows[start-1]['state'] if start else None
        origin='earlier than four seconds'
        if not prior or prior['mode']!='normal' or prior['score']!=s['score']:
            origin='restart or kickoff'
        elif start>t-40:
            origin='opponent pass' if prior['possession'][0]==1 else 'turnover from our side'
        rec = dict(seed=event['seed'],tick=t,carrier=carrier,at_entry=event['actor'],
                   goal=event['goal_tick'] is not None,observed_ticks=t-controlled[0],
                   origin=origin,source_tick=start-1,first_carrier_tick=controlled[0])
        def relative(i,shirt):
            z=rows[i]['state']
            a,b=metres(z['ours'][shirt]),metres(z['theirs'][carrier])
            return b[0]-a[0],dist(a,b)
        near = [i for i in controlled if (n:=rows[i]['state']['active'])>0 and
                relative(i,n)[0]>=.5 and relative(i,n)[1]<=10]
        goal_side = [i for i in controlled if (n:=rows[i]['state']['active'])>0 and relative(i,n)[0]>=0]
        if goal_side and goal_side[-1]==t:
            reason='behind the ball but level or goal-side of its carrier'
        elif not goal_side:
            reason='already behind throughout observed carry'
        else:
            last=goal_side[-1]
            actor=rows[last]['state']['active']
            next_step=controlled[controlled.index(last)+1]
            later_actor=rows[next_step]['state']['active']
            if actor!=later_actor:
                reason='change of controlled shirt'
            else:
                reason='carrier went past the same controlled shirt'
            rec.update(last_goal_side=last,shirt_before_crossing=actor,next_shirt=later_actor,
                       metres_apart=round(relative(last,actor)[1],2),button=rows[last]['reply'],
                       carrier_dx=round(metres(rows[last]['state']['theirs_direction'][carrier])[0],2),
                       defender_dx=round(metres(rows[last]['state']['ours_direction'][actor])[0],2))
        rec.update(kind=reason,previously_goal_side_within_10m=bool(near),
                   earlier_near_tick=near[-1] if near else None)
        results.append(rec)
    return results


def main():
    OUT.mkdir(exist_ok=True)
    reference=read(ENTRIES/'observed-entries.json')['events']
    events={}
    for e in reference:
        if e['kind']=='carry' and not e['active_goal_side'] and not e['controlled_keeper']:
            events.setdefault(e['seed'],[]).append(e)
    paths=[p for _,source,stage,arm in groups() for p in sorted(source.glob(f'{stage}-*/{arm}/match-*.json'))]
    assert len({p.name for p in paths})==len(paths)
    with ProcessPoolExecutor(2) as pool:
        records=[r for block in pool.map(trace,[(p,events.get(int(p.stem[6:]),[])) for p in paths]) for r in block]
    summary={}
    for key,subset in [('all',records),('led_to_first_goal',[r for r in records if r['goal']])]:
        summary[key]=dict(events=len(subset),origin=Counter(r['kind'] for r in subset),
                          already_trailing_origin=Counter(r['origin'] for r in subset if r['kind'].startswith('already behind')),
                          goal_side_within_10m=sum(r['previously_goal_side_within_10m'] for r in subset))
    assert len(records)==sum(map(len,events.values()))
    save(OUT/'backtrace.json',dict(summary=summary,events=records,method=(
        'Look back at most four simulated seconds before each first central entry by an already-trailing '
        'outfielder. Compare shirt and carrier while the same opponent owns the ball; bridge loose frames '
        'only until another team or shirt takes possession or the game stops. Goal-side uses pitch x.')))
    print(summary,flush=True)


if __name__=='__main__':
    main()
