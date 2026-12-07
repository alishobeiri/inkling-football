"""Use the hosted model's preference strength when reversing two actions changes its answer."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from math import log
import sqlite3

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from match_store import save
from measure_first_defender_action_values import MATCHES
from phase_controls import prompt_keys
from play_crowded_warning import read
from sampling_protocol import BALANCED_SUFFIX,MENU_SUFFIX,menu_orders,policy_id
from show_paired_outcomes_for_defensive_buttons import METRICS,records
from test_unranked_defender_options import OUT as REPLAY,SYSTEM

OUT=REPLAY/'probability-margin-when-orders-disagree'
BALANCED=SYSTEM.removesuffix(MENU_SUFFIX)+BALANCED_SUFFIX
ODDS=(1,2)


def collect_group(group,blocks):
    folder=OUT/group
    folder.mkdir(exist_ok=True)
    checkpoint=(MATCHES/'player/sampler-checkpoint.txt').read_text().strip()
    cache=DecisionCache(CACHE,BALANCED,checkpoint)
    def run(job):
        i,seed=job
        dest=folder/f'seed-{seed}.json'
        if dest.is_file():
            return read(dest)
        rows=[]
        with closing(sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)) as db:
            for r,briefs,_ in records(group,i,seed):
                old=r['choices']
                same=old['basic']==old['valued']
                agreed=old['basic'] if same else old['usual']
                picks={f'odds_{odds}':agreed for odds in ODDS}
                evidence={}
                if not same:
                    assert menu_orders(briefs[0],prompt_keys(SYSTEM))==list(briefs)
                    best=cache.choose(briefs[0],BALANCED)
                    hit=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',
                                   (policy_id(checkpoint,BALANCED),briefs[0])).fetchone()
                    measured=json.loads(hit[0])
                    scores=measured['mean_logprobs']
                    assert best==measured['key']==max(scores,key=scores.get)
                    assert set(scores)==set(r['arms']) and all(len(v)==2 for v in measured['ordered_logprobs'].values())
                    delta=scores[best]-scores[old['usual']]
                    for odds in ODDS:
                        picks[f'odds_{odds}']=best if delta>log(odds) else old['usual']
                    evidence=dict(scores=scores,by_order=measured['ordered_logprobs'],margin_vs_usual=delta)
                picks.update(consensus=agreed,usual=old['usual'])
                rows.append(dict(seed=seed,tick=r['tick'],split=not same,evidence=evidence,picks=picks,
                                 outcomes={k:{m:r['arms'][key]['outcomes'][m] for m in METRICS} for k,key in picks.items()}))
        frozen_json(dest,rows)
        return rows
    try:
        with ThreadPoolExecutor(4) as pool:
            rows=[r for batch in pool.map(run,[(i,s) for i,b in enumerate(blocks,1) for s in b]) for r in batch]
    finally:
        cache.db.close()
    totals={k:Counter() for k in ('usual','consensus',*[f'odds_{n}' for n in ODDS])}
    changed=Counter()
    for row in rows:
        for name,c in totals.items():
            c.update(row['outcomes'][name])
            changed[name]+=row['picks'][name]!=row['picks']['consensus']
    return dict(positions=len(rows),split=sum(r['split'] for r in rows),changed=changed,totals=totals)


def improves(group,name):
    totals=group['totals']
    a,b=totals['consensus'],totals[name]
    safe=all(b['goals_against']<=x['goals_against'] and b['goals_for']-b['goals_against']>=x['goals_for']-x['goals_against']
             for x in (a,totals['usual']))
    return bool(group['changed'][name]>=4 and safe and (b['goals_against']<a['goals_against'] or
                (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['their_box_entry']<=a['their_box_entry'])))


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(REPLAY/'design.json')['groups']
    frozen_json(OUT/'design.json',dict(groups=groups,odds=ODDS,method=(
        'Keep the two original one-token answers when their order reversals agree. Only on a split, score both '
        'legal next tokens on both exact hosted prefixes and compare their mean log probabilities. On screen select '
        'one of two fixed thresholds: take the strongest action, or require twice the odds of the ordinary button. '
        'Compare with consensus fallback and original play using both already verified native trajectories. '
        'Require four changes, preserved goal difference and no extra goals against versus both references, plus '
        'fewer concessions or more stable regains with no additional box entries versus consensus in every group.')))
    results={}
    chosen=None
    for phase,blocks in groups.items():
        group=collect_group(phase,blocks)
        if phase=='screen':
            choices=[f'odds_{n}' for n in ODDS if improves(group,f'odds_{n}')]
            def rank(k):
                v=group['totals'][k]
                return -v['goals_against'],v['goals_for'],v['stable_regain_by_8s'],-v['their_box_entry']
            chosen=max(choices,key=rank) if choices else None
            frozen_json(OUT/'selection.json',dict(rule=chosen))
        group['passed']=bool(chosen and improves(group,chosen))
        results[phase]=group
        save(OUT/'results.json',results)
        print(phase,group['split'],group['changed'],chosen,group['passed'],flush=True)
        if not group['passed']:
            break
    save(OUT/'decision.json',dict(advance=len(results)==3 and all(v['passed'] for v in results.values()),rule=chosen))


if __name__=='__main__':
    main()
