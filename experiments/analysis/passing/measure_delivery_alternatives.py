"""Replay three first pass buttons from identical native hard-game positions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import argparse

from audit_pre_receipt_motion import groups
from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from pass_delivery_value import BUTTONS, eligible, routes
from verify_forward_outlet_contacts import contacts

OUT = Path('runs/hard-development/defensive-reinforcement-01/pass-delivery-before-release').resolve()
HORIZON = 50
FUNCTIONS = dict(p=4,l=5,h=6)


def fixtures():
    g = groups()
    return dict(train=g['first'], tune=g['random'][:20], screen=g['screen'], confirm=g['second'])


def play(env, api, trace, snap, rows, t, button, keys, ids):
    env.set_state(snap)
    s = rows[t]['state']; n = s['active']; live = HORIZON
    loss = advanced = received = False
    first_loss = None; longest = 0; loose = 0; first_possession = None
    raw = None
    assert api.football_audit_open(bytes(trace)) == 0
    try:
        for j in range(HORIZON):
            api.football_audit_step(j)
            key = button if j == 0 else rows[t+j]['reply']
            raw = env.step(ids[keys[key]])[0][0]
            if live != HORIZON:
                continue
            if int(raw['game_mode']) or list(raw['score']) != s['score']:
                live = j+1
                continue
            team = int(raw['ball_owned_team']); shirt = int(raw['ball_owned_player']); x = float(raw['ball'][0])
            if first_possession is None and (team==1 or team==0 and shirt!=n):
                first_possession = [team,shirt,j+1]
            if first_loss is None:
                if team==1:
                    first_loss = j+1; loss = x < 0
                elif team==0:
                    received |= shirt!=n
                    advanced |= (x-s['ball'][0])*54.4 >= 8
            loose = loose+1 if team==-1 else 0
            longest = max(longest,loose)
    finally:
        api.football_audit_open(None)
    physical = contacts(trace,n,live,FUNCTIONS[button]); kick = physical['kick']; nxt = physical['after_kick']
    first = physical['first']
    return raw,dict(kicked=kick is not None, target=kick['target'] if kick else None,
                    next_touch=[nxt['side'],nxt['shirt'],nxt['tick']-kick['tick']] if nxt else None,
                    first_other=[first['side'],first['shirt']] if first else None,
                    first_possession=first_possession, received=received, loss=loss, advanced=advanced,
                    long_loose=longest>=20, live=live,
                    gf=int(raw['score'][0])-s['score'][0],ga=int(raw['score'][1])-s['score'][1])


def one(job):
    stage,path = job; dest=OUT/stage/path.name
    if dest.exists():return
    api=observer()
    from football_loop import state
    g=load_match(path); rows=g['decisions']; seed=g['seed']
    ticks=[i for i in range(len(rows)-HORIZON) if eligible(rows,i,rows[i]['reply'])]
    Random(71483+seed).shuffle(ticks); picked=[]
    for t in ticks:
        if all(abs(t-j)>=HORIZON for j in picked):picked.append(t)
        if len(picked)==12:break
    records=[]
    with TemporaryDirectory() as folder, simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]; previous=0
            for t in sorted(picked):
                for r in rows[previous:t]:raw=env.step(ids[r['action']])[0][0]
                s=rows[t]['state']; assert state(raw,12,g['features'])==s
                geom=routes(s); snap=env.get_state(); arms={}
                for key in BUTTONS:
                    raw,arms[key]=play(env,api,Path(folder)/'trace',snap,rows,t,key,keys,ids)
                    if key==rows[t]['reply']:assert state(raw,12,g['features'])==rows[t+HORIZON]['state']
                records.append(dict(tick=t,original=rows[t]['reply'],routes=geom,arms=arms))
                env.set_state(snap);raw=env.unwrapped.observation()[0];previous=t
        finally:env.close()
    save(dest,dict(seed=seed,eligible=len(ticks),records=records))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args(); fs=fixtures();OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/'design.json',dict(fixtures={k:[p.name for p in ps] for k,ps in fs.items()},sampling='First own-half open-play kick requests on a held heading, every scoreline, up to 12 seeded, non-overlapping five-second windows per match. Vary only the first button for physical credit. Train on 40 fixtures, tune intervention threshold on 20, freeze before scoring the two separate 40-match sets. Offer a choice only if safe to show; never recommend a backward loft or a projected offside alternative. Compare physically confirmed next teammate touches, own-half losses and attacking progress. Test reactive Inkling and full-time scores separately.'))
    jobs=[]
    for stage,ps in fs.items():
        (OUT/stage).mkdir(exist_ok=True);jobs.extend((stage,p) for p in ps[:args.limit])
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(one,jobs),1):
            if i%10==0 or i==len(jobs):print(f'{i}/{len(jobs)} fixtures',flush=True)

if __name__=='__main__':main()
