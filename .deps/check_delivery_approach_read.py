"""Keep each held defensive position and buttons fixed while varying wording and movement facts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from coach_wide_delivery import COACH,held_inputs
from collect_contested_touch_directions import PARENT
from delivery_approach import describe
from match_store import load_match,save
from phase_controls import prompt_keys
from play_crowded_warning import read
from sampling_protocol import displayed_keys
from test_counterattack_outlet_context import cached_player
from trace_wide_deliveries import OUT
from wide_delivery import SYSTEM,plan


def main():
    wait(COACH/'held-choices.json')
    motion=read(OUT/'defender-momentum/model.json');forecast=read(OUT/'forecast.json')
    coached=(COACH/'system.txt').read_text()
    pairs={(r['seed'],r['tick']):r for r in read(COACH/'held-choices.json')['choices']}
    menus=held_inputs(forecast);items=[]
    by_seed={int(p.stem[6:]):p for p in sources()['confirmation']}
    current_seed=None
    for seed,t,text,tag in menus:
        if seed!=current_seed:
            rows=load_match(by_seed[seed])['decisions']
            current_seed=seed
        start=tag['start']
        rows[start]['cross_forecast']=plan(rows,start,forecast)
        updated,details=describe(rows,t,text,tag,motion)
        rows[start].pop('cross_forecast')
        assert set(displayed_keys(updated,prompt_keys(coached)))==set(tag['options'])
        items.append((seed,t,tag,updated,details))
    assert {(s,t) for s,t,*etc in items}==set(pairs)
    cache=cached_player(PARENT)
    try:
        def run(item):
            seed,t,tag,text,details=item
            results={name:cache.choose(text,system) for name,system in (('motion',SYSTEM),('motion_coached',coached))}
            assert all(k in tag['options'] for k in results.values())
            return dict(**pairs[seed,t],**results,options=tag['options'],distance=details['projected_distance_m'])
        with ThreadPoolExecutor(5) as pool:
            scored=list(pool.map(run,items))
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
    report={}
    for name in ('basic','coached','motion','motion_coached'):
        c=Counter()
        for r in scored:
            d=r['distance'];c.update(offers=1,overrode=r[name]!=r['usual'],switched=r[name]=='w')
            if len(d)==2 and abs(max(d.values())-min(d.values()))>=.25:
                c.update(both_projected_and_differ=1,took_shorter_route=d[r[name]]==min(d.values()))
        report[name]=c
    save(COACH/'motion-and-coaching.json',dict(summary=report,choices=scored));print(report,flush=True)


if __name__=='__main__':main()
