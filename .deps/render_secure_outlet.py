"""Show an independently reacting pass that reached a teammate after a pressured regain."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from confirm_secure_regain_pass import OUT as REPLAYS,SOURCE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from play_crowded_warning import read
from study_second_defender import OUT


def locate():
    from audit_short_pass_aim import observer
    api=observer()
    from football_loop import state
    from measure_delivery_alternatives import FUNCTIONS
    from verify_forward_outlet_contacts import contacts
    entries=[]
    for pt in REPLAYS.glob('set-*/seed-*.json'):
        index=int(pt.parent.name[-1])
        for r in read(pt)['records']:
            a,b=r['arms']['current'],r['arms']['read']
            if a['own_half_loss'] and b['outlet'] and not b['own_half_loss'] and r['chosen'] in ('p','l'):
                entries.append((r['seed'],r['tick'],index,r))
    for seed,t,index,r in sorted(entries):
        p=SOURCE/f'first-{index}'/'current'/f'match-{seed}.json';g=load_match(p);rows=g['decisions']
        k=r['chosen']
        with TemporaryDirectory() as temp,simulator_slot():
            env,keys,ids=setup(g,p)
            try:
                raw=env.reset()[0]
                for old in rows[:t]:raw=env.step(ids[old['action']])[0][0]
                assert state(raw,12,g['features'])==rows[t]['state']
                snap=env.get_state();traces={};arms={}
                for name,arm in r['arms'].items():
                    trace=Path(temp)/name;live=50
                    env.set_state(snap);assert api.football_audit_open(bytes(trace))==0
                    hashes={}
                    try:
                        for age,b in enumerate(arm['buttons']):
                            api.football_audit_step(age);raw=env.step(ids[keys[b]])[0][0]
                            if age<50:
                                hashes[str(age+1)]=state_hash(state(raw,12,g['features']))
                                if raw['game_mode']!=0 or list(raw['score'])!=rows[t]['state']['score']:live=min(live,age+1)
                        assert state_hash(state(raw,12,g['features']))==arm['end_hash']
                    finally:api.football_audit_open(None)
                    traces[name]=contacts(trace,rows[t]['state']['active'],live,FUNCTIONS[k])
                    arms[name]=dict(checks=hashes,buttons=arm['buttons'])
            finally:env.close()
        kick=traces['read']['kick'];got=traces['read']['after_kick']
        if not kick or not got or got['side']!=0:continue
        save(OUT/'secure-outlet-video.json',dict(seed=seed,tick=t,path=str(p),arms=arms,shirt=r['tag']['shirt'],
             rival=r['tag']['rival'],receiver=got['shirt'],kick=kick,first_after=got,ordinary=r['tag']['original'],choice=k,
             outcome=r['arms']['read']['own_half_loss'],chosen_from='Lowest seed and tick where the ordinary player lost it, the new player retained a teammate outlet, and the native engine confirmed the requested type of kick reached a teammate.'))
        print(seed,t,k,r['tag']['shirt'],got['shirt'],flush=True)
        return
    raise RuntimeError('No confirmed received pass in these candidate forks.')


def render():
    from render_receiver_place_decision import render_pair
    r=read(OUT/'secure-outlet-video.json')
    name='Long pass' if r['choice']=='l' else 'Short pass'
    render_pair(Path(r['path']),r,('current','read'),('Current player',f"{name} from #{r['shirt']} to #{r['receiver']}"),
                OUT/'passing-out-of-pressure.mp4',headline=f"Our #{r['shirt']} has won the ball. Their #{r['rival']} is closing.",
                mark_decision=True,post_ticks=50,decision_label='OUTLET DECISION')


if __name__=='__main__':
    if sys.argv[1:] == ['--render']:render()
    else:locate()
