"""Verify the physical kicks and recipients behind the crossing prompt in complete matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import sleep

from match_store import load_match, save
from play_crowded_warning import read
from qualify_central_runner_cross import OUT as STUDY
from trace_native_concessions import scan

OUT=STUDY/'physical-deliveries'
KICKS={'p':'short pass','h':'high pass'}


def trace(job):
    phase,num,seed=job
    group=f'{phase}-{num}'
    folder=STUDY/group/'challenger'
    dest=OUT/group/f'seed-{seed}.json'
    if dest.exists():
        return read(dest)
    game=load_match(folder/f'match-{seed}.json')
    rows=game['decisions']
    cues=[(t,r,r['central_runner_cross']) for t,r in enumerate(rows) if r.get('central_runner_cross')]
    touches=[]
    if any(r['reply'] in tag['receivers'] for _,r,tag in cues):
        native=scan((folder/f'match-{seed}.json',OUT/group/'contacts'))
        assert native['score']==game['score']
        touches=native['touches']
    events=[]
    for tick,row,tag in cues:
        key=row['reply'];s=row['state'];n=s['active']
        e=dict(tick=tick,actor=n,chosen=key,usual=tag['original'],offered=tag['receivers'])
        events.append(e)
        if key not in tag['receivers']:
            continue
        e['named']=tag['receivers'][key]
        deadline=min(len(rows),tick+20)
        stop=next((i for i in range(tick+1,deadline) if rows[i]['state']['mode']!='normal'
                   or rows[i]['state']['score']!=s['score']),deadline)
        for j,touch in enumerate(touches):
            if touch['tick']<tick:
                continue
            if touch['tick']>=stop or (touch['team'],touch['shirt'])!=(0,n):
                break
            if touch['type']!='kicked' or touch['action'] not in ('short pass','high pass','long pass','shot','header'):
                continue
            e['physical_action']=touch['action']
            e['release_tick']=touch['tick']
            if touch['action']!=KICKS[key]:
                break
            if targets:=touch.get('targets'):
                e['native_target']=targets[-1]
            limit=min(len(rows),tick+81)
            stopped=next((i for i in range(touch['tick']+1,limit) if rows[i]['state']['mode']!='normal'
                          or rows[i]['state']['score']!=s['score']),limit)
            later=next((v for v in touches[j+1:] if v['tick']<stopped and (v['team'],v['shirt'])!=(0,n)),None)
            if later:
                e.update(first_contact=[later['team'],later['shirt']],first_contact_tick=later['tick'])
            end=rows[tick+80]['state'] if tick+80<len(rows) else game['final_state']
            e['goals_for_in_window']=end['score'][0]-s['score'][0]
            e['goals_against_in_window']=end['score'][1]-s['score'][1]
            break
    result=dict(seed=seed,score=game['score'],events=events)
    save(dest,result)
    return result


def summarize(games):
    out=Counter(full_matches=len(games))
    for game in games:
        for e in game['events']:
            out['offers']+=1
            out['changed']+=e['chosen']!=e['usual']
            if 'named' not in e:
                continue
            out['pass_selected']+=1
            if e.get('physical_action')!=KICKS[e['chosen']]:
                continue
            out['matched_physical_release']+=1
            out['lofted_releases']+=e['chosen']=='h'
            out['ground_releases']+=e['chosen']=='p'
            if 'native_target' in e:
                out['native_target_recorded']+=1
                out['native_target_matches_prompt']+=e['native_target']==e['named']
            if v:=e.get('first_contact'):
                out['next_contact_teammate']+=v[0]==0
                out['next_contact_named_teammate']+=v==[0,e['named']]
                out['next_contact_opponent']+=v[0]==1
            out['goals_for_in_8s']+=e['goals_for_in_window']
            out['goals_against_in_8s']+=e['goals_against_in_window']
    return out


def main():
    plan=read(STUDY/'design.json')
    phases=('screen','confirmation')
    OUT.mkdir(exist_ok=True)
    report={}
    for phase in phases:
        if phase=='confirmation':
            while not (STUDY/'screen.json').exists():
                sleep(5)
            if not read(STUDY/'screen.json')['passed']:
                break
        jobs=[]
        for num,seeds in enumerate(plan[phase],1):
            group=f'{phase}-{num}'
            contacts=OUT/group/'contacts'
            contacts.mkdir(parents=True,exist_ok=True)
            folder=STUDY/group/'challenger'
            while not (folder/'verified-decisions.json').exists():
                sleep(5)
            assert sorted(v['seed'] for v in read(folder/'verified-decisions.json') if v['verified_decisions']==3001)==seeds
            jobs.extend((phase,num,seed) for seed in seeds)
        with ProcessPoolExecutor(2) as pool:
            report[phase]=summarize(list(pool.map(trace,jobs)))
        save(OUT/'results.json',report)
        print(phase,report[phase],flush=True)


if __name__=='__main__':
    main()
