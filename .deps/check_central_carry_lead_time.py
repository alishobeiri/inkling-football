"""Count how often the early defensive cue fires in the possession that costs a clean sheet."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import median

from audit_clean_sheet_entries import OUT, groups
from central_carry_cover import menu, starts
from match_store import load_match, save
from play_crowded_warning import read


def one(job):
    path,entries=job
    game=load_match(path)
    rows=game['decisions']
    phase=0
    own=0
    ids=[]
    for i,r in enumerate(rows):
        s=r['state']
        if s['mode']!='normal' or (i and rows[i-1]['state']['score']!=s['score']):
            phase+=1
            own=0
        else:
            own=own+1 if s['possession'][0]==0 else 0
            if own==5:
                phase+=1
        ids.append(phase)
    central={ids[e['tick']]:e for e in entries}
    assert len(central)==len(entries)
    first=next((i for i,r in enumerate(rows) if r['state']['score'][1]),None)
    if first is None and game['final_state']['score'][1]>0:
        first=len(rows)
    found=[]
    for t,cue in starts(rows):
        if t+80>=len(rows):
            continue
        m=menu(game,t,cue,rows[t]['reply'])
        if m is None:
            continue
        tag=m[-1]
        e=central.get(ids[t])
        concession=(first is not None and t<first and ids[t]==ids[first-1])
        found.append(dict(seed=game['seed'],tick=t,early=cue['early'],scored_against=concession,
                          scored_against_in_8s=concession and first-t<=80,
                          actual_entry=e['tick'] if e else None,entry_kind=e['kind'] if e else None,
                          running_behind_at_entry=bool(e and not e['active_goal_side']),
                          switch_offered='w' in tag['options'],runner=tag['runner'],options=tag['options']))
    assert sum(r['scored_against'] for r in found)<=1
    return found


def totals(cases):
    early=[r for r in cases if r['actual_entry'] is not None and r['tick']<r['actual_entry']]
    return dict(menus=len(cases),fixtures=len({r['seed'] for r in cases}),in_final_scoring_possession=sum(r['scored_against'] for r in cases),
                within_8s_of_concession=sum(r['scored_against_in_8s'] for r in cases),
                precedes_actual_entry=len(early),precedes_entry_that_costs_clean_sheet=sum(r['scored_against'] for r in early),
                median_lead_sim_seconds=median([(r['actual_entry']-r['tick'])/10 for r in early]) if early else None,
                named_free_runner=sum(r['runner'] is not None for r in cases),switch_offered=sum(r['switch_offered'] for r in cases))


def main():
    observed=read(OUT/'observed-entries.json')
    by_seed={}
    for e in observed['events']:
        by_seed.setdefault(e['seed'],[]).append(e)
    groups_out={}
    records=[]
    for name,study,stage,arm in groups():
        paths=sorted(study.glob(f'{stage}-*/{arm}/match-*.json'))
        assert len(paths)==40
        jobs=[(p,by_seed.get(int(p.stem[6:]),[])) for p in paths]
        with ProcessPoolExecutor(2) as pool:
            rs=[r for a in pool.map(one,jobs) for r in a]
        records.extend(rs)
        groups_out[name]=totals(rs)
    result=dict(all=totals(records),groups=groups_out,events=records,
                first_goals_in_audited_fixtures=observed['total']['first_concessions'])
    save(OUT/'early-warning-coverage.json',result)
    print(result['all'],flush=True)


if __name__=='__main__':
    main()
