"""Check which chased entries actually showed the native switch button, including later automatic handoffs."""
from concurrent.futures import ProcessPoolExecutor
import re

from audit_clean_sheet_entries import OUT, groups
from match_store import load_match,save
from play_crowded_warning import read
from player_context import messages_at


def check(job):
    path,events=job
    if not events:
        return []
    game=load_match(path)
    rows=game['decisions']
    result=[]
    for e in events:
        i=e['tick']
        msg=messages_at(game,i)[1]['content']
        offered=bool(re.search(r'(?:^|\s)w=',msg))
        used=rows[i]['reply']=='w'
        if used:
            assert offered
        following=[]
        for r in rows[i:min(i+11,len(rows))]:
            s=r['state']
            if s['score']!=e['score'] or s['mode']!='normal':
                break
            following.append(r)
        first_switch=next((j for j,r in enumerate(following[:-1]) if r['reply']=='w'),None)
        first_change=next((j for j,r in enumerate(following) if r['state']['active']!=e['actor']),None)
        result.append(dict(seed=game['seed'],tick=i,actor=e['actor'],offered=offered,used=used,
            goal=e['goal_tick'] is not None,switch_in_1s=first_switch is not None,changed_in_1s=first_change is not None,
            changed_before_any_tap=first_change is not None and (first_switch is None or first_change<=first_switch)))
    return result


def main():
    select={}
    for e in read(OUT/'observed-entries.json')['events']:
        if e['kind']=='carry' and not e['active_goal_side'] and not e['controlled_keeper']:
            select.setdefault(e['seed'],[]).append(e)
    cases=[]
    for _,study,stage,arm in groups():
        paths=sorted(study.glob(f'{stage}-*/{arm}/match-*.json'))
        with ProcessPoolExecutor(2) as pool:
            cases.extend(r for batch in pool.map(check,[(p,select.get(int(p.stem[6:]),[])) for p in paths]) for r in batch)
    summary={}
    for name,rs in [('all',cases),('later_goal',[r for r in cases if r['goal']])]:
        summary[name]=dict(entries=len(rs),**{k:sum(r[k] for r in rs) for k in
            ('offered','used','switch_in_1s','changed_in_1s','changed_before_any_tap')})
    save(OUT/'baseline-switch-options.json',dict(summary=summary,events=cases,method='Read the final '
        'hosted observation on the entry tick in all 200 verified hard fixtures. Count the switch button, actual '
        'tap and any change of the active outfielder in the next simulated second before a stoppage or goal. '
        'The simulator may change control without a switch button.'))
    print(summary,flush=True)


if __name__=='__main__':
    main()
