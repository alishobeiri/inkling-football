"""Attribute paired full-match changes to the first changed defensive read and its following attack."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from bootstrap_support_role import wait
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from measure_first_touch_kick_window import observe
from play_crowded_warning import read
from qualify_coached_delivery import OUT


def trace(job):
    group,seed,t=job
    folders=[next(OUT.glob(f'{group}-*/{arm}/match-{seed}.json')) for arm in ('current','challenger')]
    games=[load_match(p) for p in folders]
    baseline=games[0]
    api=observe()
    from football_loop import state
    record=dict(seed=seed,tick=t,buttons=[g['decisions'][t]['reply'] for g in games],arms={})
    with simulator_slot(), TemporaryDirectory() as tmp:
        env,keys,ids=setup(baseline,folders[0])
        try:
            api.football_audit_reset_pose();raw=env.reset()[0]
            for row in baseline['decisions'][:t]:
                raw=env.step(ids[row['action']])[0][0]
            snap=env.get_state()
            for arm,g in zip(('current','challenger'),games,strict=True):
                env.set_state(snap)
                raw=env.unwrapped.observation()[0]
                rs=g['decisions']
                assert state(raw,12,g['features'])==rs[t]['state']
                initial=rs[t]['state']['score']
                end=min(t+80,len(rs))
                cutoff=end
                regain=None
                score_change=None
                streak=0
                log=Path(tmp)/'touches'
                assert api.football_audit_open(bytes(log))==0
                for j in range(t,end):
                    api.football_audit_step(j)
                    raw=env.step(ids[rs[j]['action']])[0][0]
                    score=list(map(int,raw['score']))
                    if score_change is None and score!=initial:
                        score_change=dict(ticks=j+1-t,ours=score[0]>initial[0],theirs=score[1]>initial[1])
                    if cutoff==end:
                        if int(raw['game_mode'])!=0 or score!=initial:
                            cutoff=j+1
                        else:
                            streak=streak+1 if raw['ball_owned_team']==0 else 0
                            if streak==3:
                                regain=j+1-t
                                cutoff=j+1
                api.football_audit_open(None)
                target=rs[end]['state'] if end<len(rs) else g['final_state']
                assert state(raw,12,g['features'])==target
                contacts=[list(map(int,line.split()[1:])) for line in log.read_text().splitlines() if line.startswith('T ')]
                record['arms'][arm]=dict(regain=regain,opponent_shot_or_header=any(
                    e[2]==1 and e[4] in (7,8) and e[0]<cutoff for e in contacts),
                    scored_within_8s=target['score'][0]-initial[0],
                    conceded_within_8s=target['score'][1]-initial[1],
                    conceded_on_initial_attack=bool(score_change and score_change['theirs'] and t+score_change['ticks']<=cutoff),
                    final=g['score'])
        finally:
            api.football_audit_open(None);api.football_audit_reset_pose();env.close()
    return record


def main():
    result={}
    for group in ('screen','confirmation'):
        wait(OUT/(group+'.json'))
        stage=read(OUT/(group+'.json'))
        jobs=[(group,r['seed'],r['first']) for r in stage['pairs'] if r['first'] is not None]
        with ProcessPoolExecutor(3) as pool:
            records=list(pool.map(trace,jobs))
        measures={}
        for arm in ('current','challenger'):
            v=[r['arms'][arm] for r in records]
            measures[arm]=dict(stable_regains=sum(a['regain'] is not None for a in v),
                opponent_shots_or_headers=sum(a['opponent_shot_or_header'] for a in v),
                conceded_on_initial_attack=sum(a['conceded_on_initial_attack'] for a in v),
                scored_within_8s=sum(a['scored_within_8s'] for a in v),conceded_within_8s=sum(a['conceded_within_8s'] for a in v))
        result[group]=dict(changed_games=len(records),measures=measures,records=records)
        save(OUT/'first-defensive-difference.json',result)
        print(group,len(records),measures,flush=True)
        if not stage['passed']:break


if __name__=='__main__':main()
