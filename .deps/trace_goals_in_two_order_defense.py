"""Trace both teams' first conceded goals and the opening defensive choice in the paired Hard matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import sleep

from match_store import load_match,save
from play_crowded_warning import read
from qualify_unranked_defender_options import OUT as STUDY
from replay_first_defender_at_loss import outcomes
from review_turnovers_in_selected_defender_matches import inspect_game

OUT=STUDY/'which-attacks-still-score'


def fixture(job):
    folder,p=job
    current,test=[load_match(folder/arm/f"match-{p['seed']}.json") for arm in ('current','challenger')]
    changes=[i for i,row in enumerate(test['decisions']) if (tag:=row.get('unranked_defender_options'))
             and row['reply']!=tag['original']]
    assert (changes[0] if changes else None)==p['first']
    result=dict(seed=p['seed'],first=p['first'],first_window=None,concessions={})
    for arm,game in [('current',current),('challenger',test)]:
        assert game['score']==p[arm]
        trace=inspect_game(game)
        goal=trace['first_goal']
        entry=trace.get('entry')
        item=dict(score=game['score'],first_concession=goal)
        if goal is not None:
            item.update(entry=entry['kind'] if entry else 'no controlled central entry',
                        actor_at_entry=entry['actor'] if entry else None,loss_in_own_half=bool(trace['losses']))
            if arm=='challenger':
                earlier=[t for t in changes if t<goal]
                item['seconds_since_last_change']=(goal-earlier[-1])/10 if earlier else None
        result['concessions'][arm]=item
    if changes:
        first=changes[0]
        if first+80<len(test['decisions']):
            assert test['decisions'][first]['state']==current['decisions'][first]['state']
            assert len([i for i in changes if first<=i<first+80])==1
            result['first_window']={arm:outcomes([r['state'] for r in g['decisions'][first+1:first+81]],
                                                 g['decisions'][first]['state'])
                                    for arm,g in [('current',current),('challenger',test)]}
    return result


def summarize(rows):
    report={}
    for arm in ('current','challenger'):
        count=Counter()
        entries=Counter()
        first=Counter()
        for row in rows:
            trace=row['concessions'][arm]
            count['matches']+=1
            if trace['first_concession'] is not None:
                count['matches_conceding']+=1
                count['after_own_half_loss']+=trace['loss_in_own_half']
                entries[trace['entry']]+=1
                if arm=='challenger':
                    age=trace['seconds_since_last_change']
                    count['before_any_change']+=age is None
                    count['within_8s_of_change']+=age is not None and age<=8
            if row['first_window']:
                first['situations']+=1
                first.update(row['first_window'][arm])
        report[arm]=dict(counts=count,first_goal_attack=entries,eight_seconds_after_first_difference=first)
    report['pairs']=rows
    return report


def main():
    OUT.mkdir(exist_ok=True)
    report={}
    for group in ('screen','confirmation'):
        if group=='confirmation' and not read(STUDY/'screen.json')['passed']:
            break
        while not (STUDY/(group+'.json')).exists():
            sleep(5)
        official=read(STUDY/(group+'.json'))
        pairs={p['seed']:p for p in official['pairs']}
        jobs=[(STUDY/f'{group}-{i}',pairs[s]) for i,block in enumerate(read(STUDY/'design.json')[group],1) for s in block]
        assert len(jobs)==len(pairs)==40
        with ProcessPoolExecutor(2) as pool:
            report[group]=summarize(list(pool.map(fixture,jobs)))
        save(OUT/'results.json',report)
        print(group,{k:v['counts'] for k,v in report[group].items() if k!='pairs'},flush=True)


if __name__=='__main__':
    main()
