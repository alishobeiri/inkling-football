"""Evaluate a one-time choice of turnover prompt against two verified whole-match continuations."""
from concurrent.futures import ProcessPoolExecutor
from time import sleep

import numpy as np

from compare_clean_defenses import frozen_json
from compare_prior_on_fresh_hard_fixtures import OUT as PRIOR
from first_defender_at_loss import menus
from match_analysis import score_totals
from match_store import load_match, save
from measure_first_defender_action_values import FRESH, MATCHES
from play_crowded_warning import read
from qualify_inkling import file_hash
from turnover_prompt_choice import conditions

OUT=FRESH/'one-prompt-choice-at-first-disagreement'


def inspect(job):
    older,newer,seed=job
    h,d=(load_match(folder/f'match-{seed}.json') for folder in (older,newer))
    assert h['finished'] and d['finished'] and h['seed']==d['seed']==seed
    assert h['frames']==d['frames']==3001 and h['system_prompt']==d['system_prompt']
    features=dict(d['features'])
    cfg=features.pop('first_defender_at_loss')
    assert cfg['wording']=='plain' and h['features']==features
    rec=dict(seed=seed,prior=h['score'],selected=d['score'],tick=None)
    for t,(a,b) in enumerate(zip(h['decisions'],d['decisions'],strict=True)):
        assert a['state']==b['state']
        if a['reply']==b['reply']:
            assert a['action']==b['action']
            continue
        tag=b['first_defender_at_loss']
        assert tag['original']==a['reply'] and b['reply'] in tag['options']
        plain,_,rebuilt=menus(d['decisions'],t,a['reply'])
        assert rebuilt==tag
        facts=conditions(b['state'],tag,b['reply'],features['defend_wide_delivery']['approach_model'])
        return dict(rec,tick=t,previous=a['reply'],updated=b['reply'],situation=plain,conditions=facts)
    assert h['final_state']==d['final_state'] and h['score']==d['score']
    return rec


def points(r,rule):
    use_prior=bool(rule and r['tick'] is not None and r['conditions'][rule[0]]==rule[1])
    return r['prior'] if use_prior else r['selected'],use_prior


def evaluate(rows,rule):
    values=[points(r,rule) for r in rows]
    return dict(**score_totals([v[0] for v in values]),earlier_prompt_selected=sum(v[1] for v in values))


def qualifies(a,b):
    return (b['wins']>=a['wins'] and b['clean_wins']>=a['clean_wins'] and b['goals_against']<=a['goals_against']
        and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against']
        and (b['clean_wins']>a['clean_wins'] or b['goals_against']<a['goals_against']))


def select(first,second):
    keys=next(r['conditions'].keys() for r in first if r['tick'] is not None)
    candidates=[]
    stages=(first,second)
    normal=[evaluate(rows,None) for rows in stages]
    for name in keys:
        for flag in (True,False):
            rule=[name,flag]
            tested=[evaluate(rows,rule) for rows in stages]
            if not all(b['earlier_prompt_selected']>=4 and qualifies(a,b) for a,b in zip(normal,tested,strict=True)):
                continue
            rank=(sum(r['clean_wins'] for r in tested),-sum(r['goals_against'] for r in tested),
                  sum(r['wins'] for r in tested),sum(r['goals_for'] for r in tested))
            candidates.append((rank,rule))
    return max(candidates,key=lambda z:z[0])[1] if candidates else None


def paired(rows):
    prior=score_totals([r['prior'] for r in rows]);selected=evaluate(rows,None)
    gain=loss=0
    deltas=[]
    for r in rows:
        a,b=(score[0]>score[1]==0 for score in (r['prior'],r['selected']))
        gain+=b and not a
        loss+=a and not b
        deltas.append(int(b)-int(a))
    rng=np.random.default_rng(10437)
    bounds=np.quantile(rng.choice(deltas,size=(10000,len(rows)),replace=True).mean(axis=1),[.025,.975])
    return dict(matches=len(rows),ever_disagreed=sum(r['tick'] is not None for r in rows),
        gained_clean_win=gain,lost_clean_win=loss,clean_win_difference_ci95=bounds.tolist(),
        prior=prior,selected=selected)


def main():
    OUT.mkdir(exist_ok=True)
    plans=read(MATCHES/'design.json')
    groups={g:plans[g] for g in ('screen','confirmation')}
    groups['fresh']=read(FRESH/'design.json')['seeds']
    frozen_json(OUT/'design.json',dict(groups=groups,method=(
        'Inspect the first action disagreement of the previous and selected hosted configurations. '
        'Verify the complete states and actions match through that point and that both input '
        'profiles differ only by the first-defender prompt. After this one observation commit '
        'to one profile for the rest of the match. Its full-time result is exactly the verified '
        'trajectory already played under that profile. Do not attribute this difference to one '
        'button. Consider only single conditions on geometry, lead, and the two visible proposals. '
        'Keep the selected configuration as fallback. A rule must select the prior one in at '
        'least four games, preserve wins, clean wins and goal difference, concede no more and '
        'improve clean wins or goals against in both earlier forties. Choose by pooled clean '
        'wins, conceded, wins, GF. Freeze before inspecting any fresh seed-level conditions. '
        'The aggregate fresh results had already been observed, so a successful rule needs '
        'further newly drawn full hard matches.')))
    data={};report={}
    chosen=None
    config=read(MATCHES/'comparison-player.json')
    for group,blocks in groups.items():
        jobs=[]
        for i,seeds in enumerate(blocks,1):
            if group=='fresh':
                h,d=PRIOR/f'block-{i}',FRESH/f'block-{i}'
            else:
                h,d=(MATCHES/f'{group}-{i}'/arm for arm in ('current','challenger'))
            for folder,expected in ((h,config['reference_sha256']),(d,config['challenger_sha256'])):
                while not (folder/'verified-decisions.json').exists():
                    sleep(8)
                assert file_hash(folder/'features.json')==expected
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
            assert all(file_hash(h/name)==file_hash(d/name) for name in ('tactics.txt','sampler-checkpoint.txt'))
            jobs.extend((h,d,s) for s in seeds)
        p=OUT/(group+'-disagreements.json')
        if p.exists():
            rows=read(p)
        else:
            with ProcessPoolExecutor(2) as pool:
                rows=list(pool.map(inspect,jobs))
            save(p,rows)
        data[group]=rows
        report[group]=paired(rows)
        if group=='confirmation':
            chosen=select(data['screen'],rows)
            frozen_json(OUT/'chosen.json',dict(rule=chosen))
            if chosen:
                for name in ('screen','confirmation'):
                    report[name]['routed']=evaluate(data[name],chosen)
        elif group=='fresh' and chosen:
            report[group]['routed']=evaluate(rows,chosen)
        save(OUT/'full-match-returns.json',report)
        print(group,report[group],flush=True)
    all_games=[r for rows in data.values() for r in rows]
    assert len({r['seed'] for r in all_games})==len(all_games)==120
    report['all']=paired(all_games)
    passed=bool(chosen and qualifies(report['fresh']['selected'],report['fresh']['routed']))
    save(OUT/'decision.json',dict(rule=chosen,advance=passed,results=report))


if __name__=='__main__':
    main()
