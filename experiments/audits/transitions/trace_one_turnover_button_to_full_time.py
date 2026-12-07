"""Identify how long a prior verified match is an exact one-button counterfactual."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from compare_clean_defenses import frozen_json
from compare_prompt_routes_to_full_time import MATCHES, FRESH, PRIOR, OUT as PAIRED
from first_defender_at_loss import menus
from match_store import load_match, save
from play_crowded_warning import read
from replay_first_defender_at_loss import outcomes
from test_counterattack_outlet_context import cached_player

OUT = PAIRED/'one-button-with-the-same-continuation'


def folders(group, index):
    if group=='fresh':
        return PRIOR/f'block-{index}', FRESH/f'block-{index}'
    parent = MATCHES/f'{group}-{index}'
    return parent/'current', parent/'challenger'


def after(game, start, end):
    rows = game['decisions']
    observed = [r['state'] for r in rows[start+1:end+1]]
    if end==len(rows):
        observed.append(game['final_state'])
    assert len(observed)==end-start
    return observed


def arm_scores(game, tick, until):
    rows = game['decisions']
    measured = {}
    for name, end in [('eight_seconds',tick+80),('thirty_seconds',tick+300),('full_time',len(rows))]:
        if end>until or end>len(rows):
            continue
        s = rows[end]['state'] if end<len(rows) else game['final_state']
        measured[name] = dict(score=s['score'])
        if name=='eight_seconds':
            measured[name]['reaction'] = outcomes(after(game,tick,end),rows[tick]['state'])
    return measured


def inspect(record, old, new, cache):
    seed, tick = record['seed'], record['tick']
    if tick is None:
        return dict(seed=seed,tick=None)
    h,d = (load_match(folder/f'match-{seed}.json') for folder in (old,new))
    assert h['score']==record['prior'] and d['score']==record['selected']
    base = dict(d['features'])
    cfg = base.pop('first_defender_at_loss')
    assert base==h['features'] and cfg['wording']=='plain' and 'central_carry_cover' not in base
    history = h['decisions']
    t0 = history[tick]
    assert t0['state']==d['decisions'][tick]['state'] and t0['reply']==record['previous']
    text,_,tag = menus(history,tick,t0['reply'])
    assert tag==d['decisions'][tick]['first_defender_at_loss'] and text==record['situation']
    assert cache.choose(text,cfg['system'])==record['updated']==d['decisions'][tick]['reply']
    until = len(history)
    checks = 0
    for i in range(tick+1,len(history)):
        # All other prompts and weights are shared. The added menu depends only on observed
        # states and this tick's underlying button. Its metadata is never an input on later ticks.
        base_button = history[i]['reply']
        offered = menus(history,i,base_button)
        if offered is not None:
            checks += 1
            if cache.choose(offered[0],cfg['system'])!=base_button:
                until = i
                break
    arms = {name:arm_scores(g,tick,until) for name,g in [('selected',d),('alternative',h)]}
    return dict(seed=seed,tick=tick,selected_button=record['updated'],alternative_button=t0['reply'],
        until=until,full_length=len(history),checks=checks,score_at_choice=t0['state']['score'],arms=arms)


def summarize(rows):
    changed = [r for r in rows if r['tick'] is not None]
    report = {}
    for horizon in ('eight_seconds','thirty_seconds','full_time'):
        usable = [r for r in changed if horizon in r['arms']['alternative']]
        result = {k:Counter() for k in ('selected','alternative')}
        effects = Counter()
        for r in usable:
            differences = {}
            for name,totals in result.items():
                entry = r['arms'][name][horizon]
                a,b = entry['score']; f,c = r['score_at_choice']
                totals.update(goals_for=a-f,goals_against=b-c)
                differences[name] = a-b
                if horizon=='eight_seconds':
                    z=entry['reaction']
                    totals.update(stable_regains=z['stable_regain_by_8s'],box_entries=z['box_before_regain'])
                if horizon=='full_time':
                    totals.update(wins=a>b,clean_wins=a>b==0)
            delta=differences['selected']-differences['alternative']
            effects['better' if delta>0 else 'worse' if delta<0 else 'tied']+=1
        report[horizon]=dict(identified=len(usable),arms=result,selected_goal_difference=effects)
    return dict(fixtures=len(rows),first_disagreements=len(changed),horizons=report)


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(PAIRED/'design.json')['groups']
    frozen_json(OUT/'design.json',dict(groups=groups,method=(
        'At the first differing defensive button, take the previously selected button once and then '
        'resume the current selected player. Check every subsequently eligible turnover prompt on the '
        'older, verified trajectory. Until the next disagreement its trajectory exactly implements '
        'that intervention. Endpoints after another disagreement require a new native rollout and '
        'are censored in this audit. Only compare changed decisions; complete cases can be selective.')))
    results={}
    all_rows=[]
    cache=cached_player(MATCHES/'player')
    try:
        for group,blocks in groups.items():
            paired={r['seed']:r for r in read(PAIRED/(group+'-disagreements.json'))}
            dest=OUT/(group+'.json')
            if dest.exists():
                rows=read(dest)
            else:
                rows=[]
                for i,seeds in enumerate(blocks,1):
                    old,new=folders(group,i)
                    for f in (old,new):
                        assert sorted(v['seed'] for v in read(f/'verified-decisions.json')
                                      if v['verified_decisions']==3001)==seeds
                    with ThreadPoolExecutor(2) as pool:
                        rows.extend(pool.map(lambda s:inspect(paired[s],old,new,cache),seeds))
                frozen_json(dest,rows)
            assert len(rows)==len(set(paired))==40
            all_rows.extend(rows)
            results[group]=summarize(rows)
            save(OUT/'results.json',results)
            print(group,results[group],flush=True)
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    results['all']=summarize(all_rows)
    save(OUT/'results.json',results)


if __name__=='__main__':
    main()
