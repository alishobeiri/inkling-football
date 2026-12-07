"""Show measured results for the two defensive suggestions and test the choices on held replays."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from compare_clean_defenses import frozen_json
from match_store import load_match, save
from measure_first_defender_action_values import MATCHES,FRESH
from play_crowded_warning import read
from sampling_protocol import displayed_keys
from phase_controls import prompt_keys
from test_counterattack_outlet_context import cached_player
from test_unranked_defender_options import OUT as REPLAY, SYSTEM, case

OUT=REPLAY/'measured-outcomes-beside-each-button'
METRICS=('goals_for','goals_against','stable_regain_by_8s','their_box_entry')


def records(group,index,seed):
    source=FRESH/f'block-{index}' if group=='fresh' else MATCHES/f'{group}-{index}'/'challenger'
    rows=read(REPLAY/group/f'seed-{seed}.json')['records']
    if not rows:
        return
    g=load_match(source/f'match-{seed}.json')
    for r in rows:
        tick=r['tick']
        _,_,a,b,tag=case(g,tick)
        assert tag['original']==g['decisions'][tick]['reply']==r['choices']['usual']
        assert set(tag['options'])==set(r['arms'])
        yield r,(a,b),tag


def fit(blocks):
    groups={name:[Counter(),Counter()] for name in ('clear','slight','all')}
    for i,seeds in enumerate(blocks,1):
        for seed in seeds:
            for r,_,tag in records('screen',i,seed):
                for prefix in (tag['strength'],'all'):
                    for k,c in zip(tag['options'],groups[prefix],strict=True):
                        c.update({m:int(r['arms'][k]['outcomes'][m]) for m in METRICS})
                        c['n']+=1
    assert groups['all'][0]['n']==read(REPLAY/'results.json')['screen']['positions']
    return groups


def calibrated(text,tag,model):
    stats=model[tag['strength']]
    if stats[0]['n']<20:
        stats=model['all']
    n=stats[0]['n']
    by_key=dict(zip(tag['options'],stats,strict=True))
    labels=text.split(' | ')
    assert len(labels)==2
    clauses=[]
    for k,label in zip(displayed_keys(text,prompt_keys(SYSTEM)),labels,strict=True):
        c=by_key[k]
        clauses.append(label+f". In {n} similar situations: {c['goals_for']} goals for, "
            f"{c['goals_against']} conceded, {c['stable_regain_by_8s']} stable regains, "
            f"{c['their_box_entry']} opponent box entries")
    return ("Historical counts compare both moves from identical past positions with eight seconds of play after each. "
            +" | ".join(clauses))


def assess(group,blocks,model):
    folder=OUT/group
    folder.mkdir(exist_ok=True)
    cache=cached_player(MATCHES/'player')
    def fixture(job):
        i,seed=job
        dest=folder/f'seed-{seed}.json'
        if dest.exists():
            return read(dest)
        results=[]
        for r,briefs,tag in records(group,i,seed):
            old=r['choices']
            votes=[cache.choose(calibrated(q,tag,model),SYSTEM) for q in briefs]
            assert all(k in r['arms'] for k in votes)
            picks=dict(usual=old['usual'],neutral=old['basic'] if old['basic']==old['valued'] else old['usual'],
                       calibrated=votes[0] if votes[0]==votes[1] else old['usual'])
            results.append(dict(seed=seed,tick=r['tick'],votes=votes,picks=picks,
                outcomes={arm:{k:r['arms'][button]['outcomes'][k] for k in METRICS} for arm,button in picks.items()}))
        frozen_json(dest,results)
        return results
    try:
        with ThreadPoolExecutor(4) as pool:
            rows=[r for group_rows in pool.map(fixture,[(i,s) for i,b in enumerate(blocks,1) for s in b]) for r in group_rows]
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    totals={k:Counter() for k in ('usual','neutral','calibrated')}
    for r in rows:
        for arm,c in totals.items():
            c.update(r['outcomes'][arm])
    changes=sum(r['picks']['calibrated']!=r['picks']['neutral'] for r in rows)
    b=totals['calibrated']
    def preserves(a):
        return b['goals_against']<=a['goals_against'] and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against']
    a=totals['neutral']
    passed=bool(changes>=5 and all(preserves(totals[k]) for k in ('usual','neutral')) and
                (b['goals_against']<a['goals_against'] or
                 (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['their_box_entry']<=a['their_box_entry'])))
    return dict(positions=len(rows),different_from_neutral=changes,totals=totals,passed=passed)


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(REPLAY/'design.json')['groups']
    train=set(s for b in groups['screen'] for s in b)
    assert all(not train.intersection(s for b in groups[g] for s in b) for g in ('confirmation','fresh'))
    frozen_json(OUT/'design.json',dict(groups=groups,method=(
        'Attach historical eight-second goals for, goals conceded, stable regains and opponent box entries '
        'to each of the two unranked defensive buttons. Fit counts only on the forty development seeds; '
        'separate clear and slight demonstration preferences when at least twenty comparisons are available. '
        'Hold the two button orders, hosted checkpoint, geometry, fallback rule and downstream responses fixed. '
        'Select the recorded native trajectory for each actual hosted answer. On each held forty, require '
        'five choices different from the uncalibrated two-order prompt, no worse goal difference or '
        'concessions than both benchmarks, and fewer concessions than uncalibrated or more regains with no '
        'extra box entries. All measured actions come from the validated same-state native replay table.')))
    model=fit(groups['screen'])
    frozen_json(OUT/'development-counts.json',model)
    report={}
    for group in ('confirmation','fresh'):
        while any(not (REPLAY/group/f'seed-{s}.json').exists() for b in groups[group] for s in b):
            sleep(5)
        report[group]=assess(group,groups[group],model)
        save(OUT/'results.json',report)
        print(group,report[group],flush=True)
        if not report[group]['passed']:
            break
    save(OUT/'decision.json',dict(advance=len(report)==2 and all(v['passed'] for v in report.values())))


if __name__=='__main__':
    main()
