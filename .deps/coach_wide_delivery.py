"""Use only first-cohort counterfactuals for coaching, then measure whether the revised cue changes choices."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from collect_contested_touch_directions import PARENT
from match_store import load_match,save
from phase_controls import options
from play_crowded_warning import read
from qualify_inkling import ROOT
from replay_wide_delivery_decisions import RESULTS
from sampling_protocol import MENU_SUFFIX
from test_counterattack_outlet_context import cached_player
from trace_wide_deliveries import OUT
from wide_delivery import SYSTEM,context,plan

COACH=OUT/'coaching'


def exemplars(paths,cfg):
    groups={};tally=Counter()
    for p in paths:
        data=read(RESULTS/'screen'/p.name.replace('match-','seed-'))['records']
        if not data:continue
        g=load_match(p);rs=g['decisions']
        for r in data:
            t=r['tick'];u,v=(r['arms'][a] for a in ('usual','read'))
            tally.update(cases=1,changed=bool(v['changes']),usual_goals_against=u['ga'],tested_goals_against=v['ga'],
                         usual_regained=u['first_regain'] is not None,tested_regained=v['first_regain'] is not None,
                         usual_opponent_shots=u['opponent_shot'],tested_opponent_shots=v['opponent_shot'])
            if not v['changes']:continue
            age,old,new=v['changes'][0]
            rs[t]['cross_forecast']=plan(rs,t,cfg)
            text,tag=context(rs,t+age,old,options(g['features'])[1]);rs[t].pop('cross_forecast')
            effect=(u['ga']-v['ga'],int(u['opponent_shot'])-int(v['opponent_shot']),
                    int(v['first_regain'] is not None)-int(u['first_regain'] is not None))
            key='improved' if effect>(0,0,0) else 'worsened' if effect<(0,0,0) else 'even'
            groups.setdefault(key,[]).append(dict(cue=text,ordinary_button=old,tested_button=new,
                usual={k:u[k] for k in ('first','first_regain','opponent_shot','ga','gf')},
                tested={k:v[k] for k in ('first','first_regain','opponent_shot','ga','gf')}))
    return dict(totals=tally,examples={k:rows[:4] for k,rows in groups.items()})


def draft():
    from dotenv import load_dotenv
    from football_loop import coach
    load_dotenv(ROOT/'.env')
    paths=sources()['screen']
    cfg=read(OUT/'forecast.json')
    evidence=exemplars(paths,cfg)
    save(COACH/'development-examples.json',evidence)
    instruction=("Write at most 70 words of instructions for a single decision when defending a cross. The only options "
        "are Inkling's ordinary button and an alternative for reaching the goal-side shooting lane (direction, sprint "
        "on the held heading, or a request to switch). The game chooses the new shirt. The small player sees the likely "
        "receiver, confidence at release, ETA and distances from @ and the next defender to the block. Distinguish when to "
        "trust the ordinary option and when to act early. No instructions for attacking, no invented thresholds, no "
        "extra buttons, and no claims about unavailable actions. Aggregate and examples use honest matched native replays "
        "with actual hosted choices. A second choice later on the same cross can also affect outcomes. In first touch, "
        "the first number is team (ours=0, theirs=1). First regain is ticks, ten per second. "+json.dumps(evidence))
    text=coach([load_match(p) for p in paths[:2]],COACH,instruction)
    (COACH/'fable.txt').write_text(text.strip()+'\n')


def held_inputs(cfg):
    from replay_wide_delivery_decisions import openings
    items=[]
    for p in sources()['confirmation']:
        game=load_match(p);rows=game['decisions']
        for t,pred in openings(rows,p,cfg):
            rows[t]['cross_forecast']=pred
            for j in range(t,min(len(rows),t+29)):
                if cue:=context(rows,j,rows[j]['reply'],options(game['features'])[1]):
                    items.append((game['seed'],j,*cue));break
            rows[t].pop('cross_forecast')
    return items


def main():
    COACH.mkdir(exist_ok=True)
    for p in sources()['screen']:
        wait(RESULTS/'screen'/p.name.replace('match-','seed-'))
    if not (COACH/'fable.txt').is_file():
        subprocess.run([str(ROOT/'.football/bin/python'),__file__,'--draft'],check=True)
    # Keep the tactical wording intact. The common decoder suffix continues to restrict the native reply.
    advice=(COACH/'fable.txt').read_text().strip()
    revised=SYSTEM.removesuffix(MENU_SUFFIX)+' '+advice+MENU_SUFFIX
    (COACH/'system.txt').write_text(revised)
    items=held_inputs(read(OUT/'forecast.json'))
    cache=cached_player(PARENT)
    try:
        def check(item):
            seed,t,text,tag=item
            a,b=(cache.choose(text,system) for system in (SYSTEM,revised))
            assert a in tag['options'] and b in tag['options']
            return dict(seed=seed,tick=t,usual=tag['original'],basic=a,coached=b)
        with ThreadPoolExecutor(4) as pool:replies=list(pool.map(check,items))
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
    counts=Counter(positions=len(replies),changed=sum(r['basic']!=r['coached'] for r in replies),
        basic_overrode=sum(r['basic']!=r['usual'] for r in replies),coached_overrode=sum(r['coached']!=r['usual'] for r in replies))
    save(COACH/'held-choices.json',dict(summary=counts,choices=replies));print(counts,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--draft']:draft()
    else:main()
