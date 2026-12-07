"""Identify missed opportunities before an opponent scores against the two-order player for the first time."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import sleep

from defensive_demonstration_context import eligible,offer
from match_store import load_match,save
from play_crowded_warning import read
from qualify_unranked_defender_options import OUT as STUDY
from trace_goals_in_two_order_defense import OUT as REVIEW
from unranked_defender_options import menu

OUT=REVIEW/'goals-before-any-changed-action'


def inspect(job):
    folder,summary=job
    seed=summary['seed']
    current,test=[load_match(folder/k/f'match-{seed}.json') for k in ('current','challenger')]
    trace=summary['concessions']['challenger']
    end=trace['first_concession']
    assert end and (summary['first'] is None or end<=summary['first'])
    counter=Counter()
    opportunities=[]
    first=max(0,end-80)
    cfg=test['features']['unranked_defender_options']
    for t in range(first,end):
        a,b=(g['decisions'][t] for g in (current,test))
        assert a['state']==b['state'] and a['reply']==b['reply']
        if not eligible(a['state']):
            continue
        counter['eligible_defensive_geometry']+=1
        original=a['reply']
        if not offer(current,t,original):
            continue
        counter['two_demonstrated_buttons']+=1
        result=menu(current,t,original)
        if not result:
            continue
        counter['two_distinct_projected_moves']+=1
        recent=any(r.get('unranked_defender_options') for r in test['decisions'][max(0,t-cfg['cooldown']+1):t])
        scheduled=t%cfg['interval']==0
        tag=b.get('unranked_defender_options')
        assert bool(tag)==(scheduled and not recent)
        opportunities.append(dict(tick=t,seconds_before_goal=(end-t)/10,scheduled=scheduled,recent=recent,
                                  shown=bool(tag),votes=tag['votes'] if tag else [],original=original))
        counter['on_schedule']+=scheduled
        counter['on_schedule_cooling_down']+=scheduled and recent
        counter['shown']+=bool(tag)
        if tag:
            counter['both_accepted_usual']+=tag['votes']==[original]*2
            counter['disagreed_on_order']+=tag['votes'][0]!=tag['votes'][1]
    if counter['shown']:
        reason='shown without a stable alternative'
    elif counter['on_schedule']:
        reason='cooldown'
    elif opportunities:
        reason='between scheduled observations'
    elif counter['two_demonstrated_buttons']:
        reason='suggested moves project less than a metre apart or lack a movement estimate'
    elif counter['eligible_defensive_geometry']:
        reason='no two-move demonstration menu'
    else:
        reason='outside defensive field conditions'
    return dict(seed=seed,concession=end,attack=trace['entry'],after_own_half_loss=trace['loss_in_own_half'],
                reason=reason,counts=counter,opportunities=opportunities)


def main():
    OUT.mkdir(exist_ok=True)
    result={}
    for phase in ('screen','confirmation'):
        if phase=='confirmation' and not read(STUDY/'screen.json')['passed']:
            break
        while not (REVIEW/'results.json').is_file() or phase not in read(REVIEW/'results.json'):
            sleep(5)
        by_seed={s:i for i,b in enumerate(read(STUDY/'design.json')[phase],1) for s in b}
        cases=[p for p in read(REVIEW/'results.json')[phase]['pairs']
               if p['concessions']['challenger'].get('first_concession') is not None and
                  p['concessions']['challenger']['seconds_since_last_change'] is None]
        jobs=[(STUDY/f"{phase}-{by_seed[p['seed']]}",p) for p in cases]
        with ProcessPoolExecutor(2) as pool:
            details=list(pool.map(inspect,jobs))
        result[phase]=dict(matches=len(details),reasons=Counter(x['reason'] for x in details),cases=details)
        save(OUT/'results.json',result)
        print(phase,result[phase]['reasons'],flush=True)


if __name__=='__main__':
    main()
