"""Measure how much warning the frozen forecast gives before a verified pass to the scorer."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import median

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from match_store import load_match,save
from phase_controls import options
from play_crowded_warning import read
from trace_wide_deliveries import OUT
from wide_delivery import context,plan


def analyze(job):
    path,goal,cfg=job
    game=load_match(path);rows=game['decisions'];can_switch=options(game['features'])[1]
    results=[]
    for release in goal['releases']:
        t=release['tick']
        if not release['direct_pass_to_shooter']:
            continue
        tag=plan(rows,t,cfg)
        first_offer=None
        actual_shirt=release['first_touch'][1]
        if tag:
            rows[t]['cross_forecast']=tag
            for i in range(t,min(t+29,goal['goal'])):
                if cue:=context(rows,i,rows[i]['reply'],can_switch):
                    first_offer=dict(age=i-t,button=cue[1]['recommended'],original=rows[i]['reply'],actor=rows[i]['state']['active'])
                    break
            rows[t].pop('cross_forecast')
        results.append(dict(seed=goal['seed'],tick=t,goal=goal['goal'],receiver=actual_shirt,
                            forecast=tag,first_offer=first_offer))
    return results


def main():
    wait(OUT/'forecast-performance.json');wait(OUT/'wide-balls-before-first-goal.json')
    cfg=read(OUT/'forecast.json');goals=read(OUT/'wide-balls-before-first-goal.json')['records']
    paths={int(p.stem[6:]):p for group in sources().values() for p in group}
    jobs=[(paths[g['seed']],g,cfg) for g in goals if any(r['direct_pass_to_shooter'] for r in g['releases'])]
    with ProcessPoolExecutor(2) as pool:
        results=[r for group in pool.map(analyze,jobs) for r in group]
    stats=Counter();leads=[]
    for r in results:
        correct=bool(r['forecast'] and r['forecast']['receiver']==r['receiver'])
        stats.update(verified_passes_to_shooter=1,forecasts=int(r['forecast'] is not None),correct=int(correct),
                     alternative_available=int(r['first_offer'] is not None),correct_and_alternative=int(correct and r['first_offer'] is not None))
        if correct and r['first_offer']:
            leads.append((r['goal']-r['tick']-r['first_offer']['age'])/10)
    report=dict(summary=stats,median_seconds_before_goal=median(leads) if leads else None,examples=results)
    save(OUT/'forecast-before-actual-shot.json',report)
    print(stats,report['median_seconds_before_goal'],flush=True)


if __name__=='__main__':main()
