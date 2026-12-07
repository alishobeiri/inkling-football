"""Locate the first conceded attack in full hard games both defensive prompts failed to win cleanly."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import median

from central_carry_cover import menu as chase_menu, starts
from compare_prompt_routes_to_full_time import OUT as PAIRED
from long_carry_screen import menu as midfield_menu, openings
from match_store import load_match, save
from measure_first_defender_action_values import MATCHES, FRESH
from play_crowded_warning import read
from review_turnovers_in_selected_defender_matches import inspect_game
from shot_preparation import metres

OUT=PAIRED/'attacks-both-prompts-allowed'


def inspect(job):
    path,pair=job
    g=load_match(path);rows=g['decisions']
    case=inspect_game(g)
    assert g['score']==pair['selected']
    events=[i for i,r in enumerate(rows) if 'first_defender_at_loss' in r]
    case.update(prior_score=pair['prior'],same_game=pair['tick'] is None,
        first_change=pair['tick'],first_turnover_menus=len(events))
    if case['first_goal'] is None:
        return case
    start=max(0,case['start']-1);end=case['first_goal']
    case['applicable']={}
    for name,gen,describe in [('central_chase',starts,chase_menu),('midfield_cover',openings,midfield_menu)]:
        cues=[i for i,tag in gen(rows) if start<=i<end and describe(g,i,tag,rows[i]['reply'])]
        case['applicable'][name]=cues
    case['applicable']['turnover']=[i for i in events if start<=i<end]
    last=next((i for i in range(end-1,start-1,-1) if rows[i]['state']['possession'][0]==1),None)
    if last is None:
        case['last_opponent']=None
        return case
    shirt=rows[last]['state']['possession'][1]
    first=last;source=None
    for i in range(last-1,start-1,-1):
        z=rows[i]['state']
        if z['mode']!='normal':
            break
        if z['possession']==[1,shirt]:
            first=i
        elif z['possession'][0]>=0:
            source=z['possession']
            break
    b=metres(rows[first]['state']['ball'])
    case['last_opponent']=dict(shirt=shirt,first_owned_tick=first,seconds_to_goal=(end-first)/10,
        previous_owner=source,depth_m=round(b[0]+54.4,1),width_m=round(abs(b[1]),1))
    return case


def summarize(rows):
    conceded=[r for r in rows if r['first_goal'] is not None]
    cover=Counter()
    source=Counter()
    delay=[]
    for r in conceded:
        options=[k for k,v in r['applicable'].items() if v]
        cover[' + '.join(sorted(options)) or 'none']+=1
        if not (z:=r['last_opponent']):
            source['no opponent owner in attack']+=1
        elif not z['previous_owner']:
            source['previous owner outside attack']+=1
        elif z['previous_owner'][0]==0:
            source['took possession from us']+=1
        else:
            source['received after another opponent']+=1
            delay.append(z['seconds_to_goal'])
    return dict(games=len(rows),conceded_first=len(conceded),with_any_turnover_menu=sum(r['first_turnover_menus']>0 for r in rows),
        applicable_in_scoring_attack=cover,after_home_loss=sum(bool(r['losses']) for r in conceded),
        missed_home_turnover_bounds=Counter(' + '.join(v['missed']) or 'eligible' for r in conceded for v in r['losses']),
        last_opponent_observed=source,median_s_from_opponent_receipt_to_goal=median(delay) if delay else None)


def main():
    OUT.mkdir(exist_ok=True)
    jobs=[]
    plans=read(PAIRED/'design.json')['groups']
    for group,bs in plans.items():
        cases={r['seed']:r for r in read(PAIRED/(group+'-disagreements.json'))}
        for i,seeds in enumerate(bs,1):
            folder=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
            jobs.extend((folder/f'match-{s}.json',cases[s]) for s in seeds)
    with ProcessPoolExecutor(2) as pool:
        cases=list(pool.map(inspect,jobs))
    assert len(cases)==len({r['seed'] for r in cases})==120
    both=[r for r in cases if all(not (s[0]>s[1]==0) for s in (r['score'],r['prior_score']))]
    save(OUT/'cases.json',cases)
    report={k:summarize(v) for k,v in [('all',cases),('neither_clean_win',both),
        ('identical_actions_neither_clean_win',[r for r in both if r['same_game']])]}
    save(OUT/'coverage.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
