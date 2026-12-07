"""Check the actual last touch on established own-half possessions preceding a first concession."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_contested_first_touches import OUT,sources
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from measure_first_touch_kick_window import observe,PHASES
from play_crowded_warning import read


def one(job):
    path,goal=job
    api=observe()
    from football_loop import state
    g=load_match(path);rows=g['decisions'];p=goal['chain']
    start=max(0,p['start']-12);stop=p['opponent_tick']+1
    with simulator_slot(),TemporaryDirectory() as tmp:
        env,_,ids=setup(g,path)
        log=Path(tmp)/'touches'
        try:
            api.football_audit_reset_pose()
            raw=env.reset()[0]
            for i in range(start):raw=env.step(ids[rows[i]['action']])[0][0]
            assert state(raw,12,g['features'])==rows[start]['state']
            assert api.football_audit_open(bytes(log))==0
            for i in range(start,stop):
                api.football_audit_step(i)
                raw=env.step(ids[rows[i]['action']])[0][0]
            assert state(raw,12,g['features'])==rows[stop]['state']
        finally:
            api.football_audit_open(None);api.football_audit_reset_pose();env.close()
        events=[list(map(int,l.split()[1:])) for l in log.read_text().splitlines() if l.startswith('T ')]
    # Stop just before the first observed opponent possession. Native contacts that occur
    # during the transition into that observation are included.
    own=[e for e in events if e[2]==0 and e[0]<p['opponent_tick']]
    last=own[-1] if own else None
    native=PHASES[last[4]] if last else 'unobserved'
    return dict(seed=g['seed'],shirt=rows[p['end']]['state']['possession'][1],tick=p['end'],
        action=p['action'],last_physical=native,physical_tick=last[0] if last else None,
        observed_button_at_contact=rows[last[0]]['action'] if last else None,
        physical_shirt=last[3] if last else None,age_at_last_control=p['end']-last[0] if last else None,
        opponent_seconds_to_goal=(goal['tick']-p['opponent_tick'])/10)


def main():
    goals=read(OUT/'stable-possession-before-concessions.json')['goals']
    paths={int(p.stem[6:]):p for ps in sources().values() for p in ps}
    jobs=[(paths[e['seed']],e) for e in goals if e['first'] and e['chain'].get('our_x',0)<0
          and e['chain']['opponent_xy'] and e['chain']['opponent_xy'][0]<0]
    with ProcessPoolExecutor(3) as pool:results=list(pool.map(one,jobs))
    summary={k:Counter(r['last_physical'] for r in rs) for k,rs in (
        ('all_established_own_half_losses',results),('right_on_final_owned_tick',[r for r in results if r['action']=='right']))}
    save(OUT/'native-last-touch-before-deep-loss.json',dict(summary=summary,records=results,
         method='Follow the most recent established possession ending in our half before a first concession where the next opponent observed control is also in our half. Check the native last physical touch by our team before that opponent control, and the button at the final owned tick. These are outcome-selected examples.'))
    print(summary,flush=True)


if __name__=='__main__':main()
