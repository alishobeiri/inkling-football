"""Compare the existing defense-trained and general Inkling checkpoints on identical defensive choices."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from sqlite3 import connect

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from match_store import save
from measure_first_defender_action_values import MATCHES
from play_crowded_warning import read
from sampling_protocol import defense_sampler, policy_id
from show_paired_outcomes_for_defensive_buttons import METRICS,records
from test_unranked_defender_options import OUT as NEUTRAL,SYSTEM

OUT=NEUTRAL/'defensive-checkpoint-on-identical-choices'
METHODS=('defender','resolve_split','both_agree')


def consensus(votes,usual):
    return votes[0] if votes[0]==votes[1] else usual


def assess(group,blocks,model,default):
    directory=OUT/group
    directory.mkdir(exist_ok=True)
    cache=DecisionCache(CACHE,SYSTEM,model)
    def fixture(job):
        i,seed=job
        dest=directory/f'seed-{seed}.json'
        if dest.exists():
            return read(dest)
        rows=[]
        with closing(connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)) as checked:
            for e,briefs,tag in records(group,i,seed):
                p=e['choices']
                usual=p['usual']
                ordinary=[p['basic'],p['valued']]
                for key,text in zip(ordinary,briefs,strict=True):
                    old=checked.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',
                                        (policy_id(default,SYSTEM),text)).fetchone()
                    assert old and json.loads(old[0])['key']==key
                specialist=[cache.choose(text,SYSTEM) for text in briefs]
                assert all(k in e['arms'] for k in specialist)
                held=consensus(ordinary,usual)
                trained=consensus(specialist,usual)
                picks=dict(usual=usual,general=held,defender=trained,
                           resolve_split=held if ordinary[0]==ordinary[1] else trained,
                           both_agree=held if held==trained else usual)
                rows.append(dict(tick=e['tick'],seed=seed,general=ordinary,defender=specialist,picks=picks,
                                 outcomes={method:{m:e['arms'][key]['outcomes'][m] for m in METRICS}
                                           for method,key in picks.items()}))
        frozen_json(dest,rows)
        return rows
    try:
        with ThreadPoolExecutor(4) as pool:
            rows=[r for out in pool.map(fixture,[(i,s) for i,b in enumerate(blocks,1) for s in b]) for r in out]
    finally:
        cache.db.close()
    totals={k:Counter() for k in ('usual','general',*METHODS)}
    changes=Counter()
    for r in rows:
        for arm,c in totals.items():
            c.update(r['outcomes'][arm])
            changes[arm]+=r['picks'][arm]!=r['picks']['general']
    return dict(positions=len(rows),totals=totals,different_from_general=changes)


def qualifies(summary,method):
    totals=summary['totals']
    a,b=totals['general'],totals[method]
    return bool(summary['different_from_general'][method]>=4 and
                all(b['goals_against']<=x['goals_against'] and b['goals_for']-b['goals_against']>=x['goals_for']-x['goals_against']
                    for x in (a,totals['usual'])) and
                (b['goals_against']<a['goals_against'] or
                 (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['their_box_entry']<=a['their_box_entry'])))


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(NEUTRAL/'design.json')['groups']
    cfg=read(MATCHES/'player/features.json')
    default=(MATCHES/'player/sampler-checkpoint.txt').read_text().strip()
    trained=cfg['passing_target_comparison']['hard_defense_rl']['sampler']
    assert defense_sampler(cfg,SYSTEM,default)==default and trained!=default
    frozen_json(OUT/'design.json',dict(groups=groups,ordinary=default,trained=trained,system=SYSTEM,
        method=('Ask the already-trained Hard-defense Inkling checkpoint the exact same prompts in both orders. '
        'Verify archived ordinary replies against the ordinary checkpoint cache. Consider specialist consensus, '
        'using it only when ordinary orders disagree, or acting on a changed move only when both model '
        'consensuses agree. All four actual votes come from hosted Inkling with identical menus; both legal '
        'moves already have independently verified eight-second trajectories. Pick once on the first forty '
        'fixtures; require four changes versus ordinary consensus, no more concessions, no worse goal '
        'difference than ordinary consensus and usual, and fewer goals conceded or more stable regains with '
        'no additional box entries versus ordinary consensus on each of two disjoint held sets.')))
    report={}
    chosen=None
    for group,blocks in groups.items():
        r=assess(group,blocks,trained,default)
        if group=='screen':
            options=[k for k in METHODS if qualifies(r,k)]
            def rank(k):
                c=r['totals'][k]
                return -c['goals_against'],c['goals_for']-c['goals_against'],c['stable_regain_by_8s'],-c['their_box_entry']
            chosen=max(options,key=rank) if options else None
            frozen_json(OUT/'selection.json',dict(method=chosen))
        r['chosen']=chosen
        r['passed']=bool(chosen and qualifies(r,chosen))
        report[group]=r
        save(OUT/'results.json',report)
        print(group,chosen,r['passed'],r['different_from_general'],flush=True)
        if not r['passed']:
            break
    save(OUT/'decision.json',dict(advance=len(report)==3 and all(v['passed'] for v in report.values()),chosen=chosen))


if __name__=='__main__':
    main()
