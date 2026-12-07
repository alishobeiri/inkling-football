"""Separate actual opponent passes from shots in the wide-ball trigger before concessions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_contested_first_touches import OUT as PRIOR, sources
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from measure_first_touch_kick_window import observe
from play_crowded_warning import read
from trace_wide_deliveries import OUT


def trace(job):
    path,goal=job
    game=load_match(path)
    seed=game['seed'];rows=game['decisions'];tick=goal['tick']
    entries=[r for r in read(OUT/'current'/path.name) if 0<tick-r['tick']<45]
    if not entries:
        return dict(seed=seed,goal=tick,releases=[])
    api=observe()
    from football_loop import state
    start=min(r['tick'] for r in entries)-3
    with simulator_slot(),TemporaryDirectory() as tmp:
        log=Path(tmp)/'touches'
        env,_,ids=setup(game,path)
        try:
            api.football_audit_reset_pose();raw=env.reset()[0]
            for i in range(start):
                raw=env.step(ids[rows[i]['action']])[0][0]
            assert state(raw,12,game['features'])==rows[start]['state']
            assert api.football_audit_open(bytes(log))==0
            for i in range(start,tick):
                api.football_audit_step(i)
                raw=env.step(ids[rows[i]['action']])[0][0]
            assert state(raw,12,game['features'])==rows[tick]['state']
        finally:
            api.football_audit_open(None);api.football_audit_reset_pose();env.close()
        events=[list(map(int,line.split()[1:])) for line in log.read_text().splitlines() if line.startswith('T ')]
    output=[]
    for r in entries:
        at=r['tick']
        kicked=next((a for a in reversed(events) if at-2<=a[0]<at and a[2]==1 and a[4] in (4,5,6,7,8)),None)
        after=[a for a in events if a[0]>=at]
        first=after[0] if after else None
        # Link the pass to the final strike of this goal, allowing a deflection by our team after it.
        direct=False
        if kicked and kicked[4] in (4,5,6) and first and first[2]==1 and first[3]!=kicked[3]:
            attacking=[j for j,a in enumerate(after) if a[2]==1]
            final_index=attacking[-1]
            strike=after[final_index]
            direct=(strike[4] in (7,8) and tick-strike[0]<=25
                    and all(a[2:4]==first[2:4] for a in after[:final_index+1])
                    and all(r['state']['mode']=='normal' and r['state']['score']==rows[at]['state']['score']
                            for r in rows[at:tick]))
        output.append(dict(tick=at,kick_type=kicked[4] if kicked else None,
            passer=kicked[3] if kicked else None,first_touch=first[2:5] if first else None,
            corner=r['corner'],direct_pass_to_shooter=direct))
    return dict(seed=seed,goal=tick,releases=output)


def main():
    paths={int(p.stem[6:]):p for ps in sources().values() for p in ps}
    cases=[g for g in read(PRIOR/'stable-possession-before-concessions.json')['goals'] if g['first']]
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(trace,[(paths[g['seed']],g) for g in cases]))
    counts=Counter()
    for g in results:
        rs=g['releases']
        counts.update(first_concessions=1,any_geometry_match=bool(rs),
            measured_pass_or_lob=any(r['kick_type'] in (4,5,6) for r in rs),
            direct_pass_to_shooter=any(r['direct_pass_to_shooter'] for r in rs),
            only_shots_or_headers=bool(rs) and all(r['kick_type'] in (7,8) for r in rs))
    save(OUT/'wide-balls-before-first-goal.json',dict(summary=counts,records=results))
    print(counts,flush=True)


if __name__=='__main__':
    main()
