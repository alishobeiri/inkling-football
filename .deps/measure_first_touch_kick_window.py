"""Record the visible motion on a regain and the physical result of asking for a pass."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from build_referee_touch_observer import OUT as LIB
from compare_clean_defenses import frozen_json
from first_touch_kick import cues
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_counterattack_exposure import OUT as STUDY
from match_store import load_match,save
from measure_delivery_alternatives import FUNCTIONS
from pass_delivery_value import routes
from play_crowded_warning import read
from probe_incoming_receiver_policy import starts
from shot_preparation import metres
from study_second_defender import files
from test_first_touch_pass_or_carry import offer
from verify_forward_outlet_contacts import contacts

OUT=STUDY/'can-the-player-kick'
PHASES=('none','running','controlling','trapping','short pass','long pass','lob','heading','shooting',
        'deflecting','catching','challenging','stumbling','sliding','special')


def observe():
    lib=LIB.with_name('referee-phase-observer')
    sys.path.insert(0,str(lib))
    import _gameplayfootball as native
    assert Path(native.__file__).resolve()==lib/'_gameplayfootball.so'
    api=ctypes.CDLL(native.__file__)
    api.football_audit_open.argtypes=[ctypes.c_char_p]
    api.football_audit_step.argtypes=[ctypes.c_int]
    api.football_audit_motion_phase.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
    api.football_audit_pose.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_float)]
    return api


def phase(api,n):
    sample=(ctypes.c_int*2)()
    assert api.football_audit_motion_phase(0,n,sample)
    assert 0<=sample[0]<len(PHASES) and sample[1]>=0
    return list(sample)


def scan(path,stage):
    dest=OUT/stage/path.name
    if dest.exists():return read(dest)
    api=observe()
    from football_loop import state
    g=load_match(path);rs=g['decisions'];cases=starts(rs,g['seed'],{},offer,before_first_concession=False)
    results=[]
    with simulator_slot(),TemporaryDirectory() as tmp:
        env,keys,ids=setup(g,path)
        try:
            api.football_audit_reset_pose()
            raw=env.reset()[0];cursor=0
            for t,(_,tag) in cases:
                for row in rs[cursor:t]:raw=env.step(ids[row['action']])[0][0]
                s=rs[t]['state'];assert state(raw,12,g['features'])==s
                cursor=t;snap=env.get_state();n=s['active'];k=tag['ground']
                motion=phase(api,n);target=routes(s)[k]['shirt']
                angles=(ctypes.c_float*3)()
                assert api.football_audit_pose(0,n,target,angles)
                arms={}
                for plan in ('ordinary','immediate','after_challenge','carry'):
                    env.set_state(snap);raw=env.unwrapped.observation()[0]
                    assert phase(api,n)==motion
                    log=Path(tmp)/'trace'
                    assert api.football_audit_open(bytes(log))==0
                    request=None;loss=None;outlet=False;advanced=False;live=50;track=True
                    try:
                        for j in range(50):
                            button=rs[t+j]['reply']
                            if j==0 and plan=='carry':button=tag['run']
                            if j==0 and plan=='immediate':button=k;request=0
                            if plan=='after_challenge' and request is None and j<=6 and track:
                                if raw['ball_owned_team']==0 and raw['ball_owned_player']==n and raw['active']==n:
                                    if phase(api,n)[0] in (1,2,3):
                                        button=k;request=j
                                    elif j<6:
                                        button='5'
                                else:
                                    track=False
                            api.football_audit_step(j);raw=env.step(ids[keys[button]])[0][0]
                            if j>=live:continue
                            if raw['game_mode']!=0 or list(raw['score'])!=s['score']:live=j;continue
                            if loss is None:
                                if raw['ball_owned_team']==1:loss=dict(tick=j+1,at=metres(raw['ball']))
                                if raw['ball_owned_team']==0:
                                    outlet|=raw['ball_owned_player']!=n
                                    advanced|=(float(raw['ball'][0])-s['ball'][0])*54.4>=8
                        end=state(raw,12,g['features'])
                        if plan=='ordinary':assert end==rs[t+50]['state']
                    finally:api.football_audit_open(None)
                    c=contacts(log,n,live,FUNCTIONS[k])
                    arms[plan]=dict(kicked=c['kick'] is not None,physical_receiver=c['after_kick'],request=request,
                        lost=loss,linked=bool(outlet),advanced=bool(advanced),safe=bool(outlet and not loss),
                        gf=end['score'][0]-s['score'][0],ga=end['score'][1]-s['score'][1],end=state_hash(end))
                results.append(dict(seed=g['seed'],tick=t,phase=motion,body_facing=float(angles[0]),target=target,
                    x=cues(rs,t,k),button=k,ordinary=tag['original'],run=tag['run'],arms=arms))
                env.set_state(snap);raw=env.unwrapped.observation()[0]
        finally:api.football_audit_open(None);api.football_audit_reset_pose();env.close()
    save(dest,results)
    return results


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method='On the selected hard player, split 120 verified fixtures by match into training and two held cohorts. In up to three randomly sampled first-touch opportunities per game, record the controlled avatar’s current animation category, current frame and body alignment before any button. Fork the ordinary action, a ground-pass request now, waiting up to six ticks on the current heading for a running/control/trap animation before requesting that same ground pass, and a forward carry. Use identical archived followup controls beyond the intervention. Verify the ordinary end state. Count native kick contacts, turnovers, protected teammate outlets, progress and goals over five seconds.'))
    for stage,paths in files().items():
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            rows=[r for batch in pool.map(partial(scan,stage=stage),paths) for r in batch]
        sums={k:Counter() for k in ('ordinary','immediate','after_challenge','carry')};phases={}
        for r in rows:
            phase_name=PHASES[r['phase'][0]]
            d=phases.setdefault(phase_name,Counter())
            d.update(n=1,kick=r['arms']['immediate']['kicked'],lost=bool(r['arms']['immediate']['lost']))
            for name,v in r['arms'].items():
                sums[name].update(kicked=v['kicked'],lost=bool(v['lost']),safe=v['safe'],advanced=v['advanced'],
                                  gf=v['gf'],ga=v['ga'])
        report=dict(positions=len(rows),phases=phases,actions=sums)
        save(OUT/(stage+'.json'),report)
        print(stage,report,flush=True)


if __name__=='__main__':main()
