"""Render an independently reacting first-touch fork where the requested kick never happened."""
from pathlib import Path
from tempfile import TemporaryDirectory
from collect_first_touch_action_values import OUT as BANK,sources
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_counterattack_exposure import OUT
from match_store import load_match,save
from measure_delivery_alternatives import FUNCTIONS
from measure_first_touch_kick_window import observe,phase,PHASES
from play_crowded_warning import read
from test_first_touch_pose_prompt import OUT as POSES
from verify_forward_outlet_contacts import contacts


def check(path,r,mode,kick):
    api=observe()
    from football_loop import state
    game=load_match(path);rs=game['decisions'];t=r['tick'];keys_to_show=(r['tag']['original'],kick)
    with simulator_slot(),TemporaryDirectory() as tmp:
        env,keys,ids=setup(game,path)
        try:
            api.football_audit_reset_pose()
            obs=env.reset()[0]
            for row in rs[:t]:obs=env.step(ids[row['action']])[0][0]
            s=rs[t]['state'];assert state(obs,12,game['features'])==s
            if PHASES[phase(api,s['active'])[0]]!=mode:raise ValueError('Avatar pose changed in replay.')
            snap=env.get_state();tracks={};details={}
            for button in keys_to_show:
                env.set_state(snap);arm=r['arms'][button];live=50;checks={}
                f=Path(tmp)/button
                assert api.football_audit_open(bytes(f))==0
                try:
                    for j,action in enumerate(arm['buttons']):
                        api.football_audit_step(j);obs=env.step(ids[keys[action]])[0][0]
                        if j<50:
                            checks[str(j+1)]=state_hash(state(obs,12,game['features']))
                            if obs['game_mode']!=0 or list(obs['score'])!=s['score']:live=min(live,j+1)
                    assert state_hash(state(obs,12,game['features']))==arm['end_hash']
                finally:api.football_audit_open(None)
                native=contacts(f,s['active'],live,FUNCTIONS[kick])
                if button==kick and (native['kick'] or not native['first'] or native['first']['side']!=1):return
                tracks[button]=dict(buttons=arm['buttons'],checks=checks)
                details[button]=dict(kick=native['kick'],first_touch=native['first'],lost=arm['own_half_loss'],
                                    advanced=arm['advanced'],outlet=arm['outlet'])
        finally:api.football_audit_reset_pose();env.close()
    return tracks,details,s['active']


def main():
    for group in ('check','repeat'):
        by_seed={int(p.stem[6:]):p for p in sources()[group]}
        for pose in sorted((POSES/group).glob('match-*.json'),key=lambda p:int(p.stem[6:])):
            for row in read(pose):
                if row['motion']!='challenging':continue
                source=BANK/group/f"seed-{row['seed']}.json"
                if not source.exists():continue
                r=next(v for v in read(source)['records'] if v['tick']==row['tick'])
                kick=r['tag']['ground'];ordinary=r['tag']['original'];a=r['arms'][ordinary];b=r['arms'][kick]
                if kick==ordinary or not b['own_half_loss'] or a['end_hash']!=b['end_hash']:continue
                p=by_seed[r['seed']];confirmed=check(p,r,row['motion'],kick)
                if not confirmed:continue
                tracks,details,shirt=confirmed
                from render_receiver_place_decision import render_pair
                dest=OUT/'still-finishing-the-tackle.mp4'
                render_pair(p,dict(seed=r['seed'],tick=r['tick'],arms=tracks),(ordinary,kick),
                            ('Current player','Ground pass requested'),dest,
                            headline=f"Our #{shirt} has the ball but is still finishing the tackle",
                            mark_decision=True,post_ticks=50,decision_label='FIRST TOUCH')
                save(OUT/'kick-phase-clip.json',dict(seed=r['seed'],tick=r['tick'],motion=row['motion'],shirt=shirt,
                    buttons=[ordinary,kick],observed=details,video=dest.name,
                    same_native_states_in_first_five_seconds=sum(tracks[ordinary]['checks'][str(j)]==tracks[kick]['checks'][str(j)] for j in range(1,51)),
                    selection='First held seed and tick where the player is still challenging, the two opening buttons differ, both runs reached the same fifteen-second native observation, and the pass button was followed by an opponent touch before any native kick.'))
                return
    raise RuntimeError('No verified contrasting native clip yet.')


if __name__=='__main__':main()
