"""Attribute paired outlet changes and count unique goals after established own-half possessions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from bootstrap_support_role import wait
from match_store import load_match, save
from play_crowded_warning import read
from qualify_own_half_outlet_evidence import OUT


def turnovers(rows):
    us = 0
    last_own = None
    previous = None
    results = Counter()
    watching = None
    for i,r in enumerate(rows):
        s=r['state']
        if previous and s['score'][1] > previous['score'][1] and watching is not None and i-watching<=100:
            results['goals_within_10s_before_recovery']+=1
        if s['mode']!='normal' or previous is None or previous['score']!=s['score']:
            us=0
            last_own=watching=None
        if s['mode']=='normal':
            team=s['possession'][0]
            if team==0:
                us+=1
                last_own=s
                results['own_half_possession_ticks']+=s['ball'][0]<0
                if us>=3:
                    watching=None
            elif team==1:
                if us>=3 and last_own['ball'][0]<0 and s['ball'][0]<0:
                    results['own_half_turnovers']+=1
                    watching=i
                us=0
                last_own=None
        previous=s
    return dict(results)


def after_change(rows,t):
    initial=rows[t]['state']
    until=rows[t+1:t+81]
    live=[]
    for r in until:
        s=r['state']
        if s['mode']!='normal' or s['score']!=initial['score']:
            break
        live.append(s)
    rivals=next((s for s in live if s['possession'][0]==1),None)
    return dict(observed_ticks=len(until),our_ticks=sum(s['possession'][0]==0 for s in live),
                they_enter_box=any(s['possession'][0]==1 and s['ball'][0]<-.7 and abs(s['ball'][1])<.24 for s in live),
                lost_in_our_half=bool(rivals and rivals['ball'][0]<0),
                gf=until[-1]['state']['score'][0]-initial['score'][0],
                ga=until[-1]['state']['score'][1]-initial['score'][1])


def compare(job):
    folder,seed=job
    arms=('current','challenger')
    games={a:load_match(folder/a/f'match-{seed}.json') for a in arms}
    rows={a:g['decisions']+[dict(state=g['final_state'])] for a,g in games.items()}
    whole={a:turnovers(rows[a]) for a in arms}
    first=None
    for i,(u,v) in enumerate(zip(games['current']['decisions'], games['challenger']['decisions'],strict=True)):
        assert u['state']==v['state']
        if u['reply']==v['reply']:
            continue
        tag=v['hard_game_read']
        assert tag['original']==u['reply'] and v['reply'] in tag['options']
        first=dict(tick=i,kind=tag['pass_situation'],buttons=[u['reply'],v['reply']],
                   arms={a:after_change(rows[a],i) for a in arms})
        break
    return dict(seed=seed,whole=whole,first=first)


def main():
    design=read(OUT/'design.json')
    report={}
    for group in ('screen','confirmation'):
        if group=='confirmation' and not read(OUT/'screen.json')['passed']:
            break
        wait(OUT/(group+'.json'))
        jobs=[]
        for i,seeds in enumerate(design[group],1):
            folder=OUT/f'{group}-{i}'
            for arm in ('current','challenger'):
                verified=read(folder/arm/'verified-decisions.json')
                assert sorted(r['seed'] for r in verified if r['verified_decisions']==3001)==seeds
            jobs.extend((folder,seed) for seed in seeds)
        with ProcessPoolExecutor(2) as pool:
            games=list(pool.map(compare,jobs))
        overall={}
        changes={}
        for arm in ('current','challenger'):
            counts=Counter()
            for r in games:
                counts.update(r['whole'][arm])
            overall[arm]=counts
        for kind in ('fresh','pending'):
            found=[g['first'] for g in games if g['first'] and g['first']['kind']==kind]
            totals={}
            for arm in ('current','challenger'):
                counts=Counter()
                for r in found:
                    counts.update(r['arms'][arm])
                totals[arm]=counts
            changes[kind]=dict(fixtures=len(found),arms=totals)
        report[group]=dict(fixtures=len(games),whole=overall,immediately_after_first_changed_button=changes,games=games,
            method='Count an established possession after three recorded own on-ball observations, bridging unowned balls. '
            'Both the last own touch location and next rival possession must be in our half. Count a goal once within '
            'ten seconds of such a loss and before either a restart or three own-possession observations. '
            'Show the first actual button change separately over up to eight seconds of subsequent reactive play.')
        save(OUT/'paired-own-half-losses.json',report)
        print(group,overall,changes,flush=True)


if __name__=='__main__':
    main()
