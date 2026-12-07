"""Compare buttons after a carrier has taken several touches and a defender is still close."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from random import Random

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from carrier_under_pressure import cue
from play_crowded_warning import read
from qualify_coached_delivery import OUT as CHAMPION
from short_pass_projection import UNIT

OUT = CHAMPION / 'keeping-the-ball-after-reception'
WINDOW = 30


def openings(rows, seed):
    cases = []
    last = -100
    for t in range(3,len(rows)-WINDOW):
        if t-last < WINDOW:
            continue
        if detail := cue(rows,t):
            cases.append((t,detail))
            last=t
    rng = Random(seed+702941)
    return sorted(rng.sample(cases,min(5,len(cases))))


def run(path):
    dest = OUT / path.name
    if dest.exists():
        return read(dest)
    from football_loop import state
    game = load_match(path)
    rows, fs = game['decisions'], game['features']
    results = []
    with simulator_slot():
        env,keys,ids = setup(game,path)
        try:
            raw = env.reset()[0]
            cursor = 0
            for tick, info in openings(rows,game['seed']):
                for row in rows[cursor:tick]:
                    raw = env.step(ids[row['action']])[0][0]
                initial = rows[tick]['state']
                assert state(raw,12,fs) == initial
                snap = env.get_state()
                cursor = tick
                usual = rows[tick]['reply']
                actions = [usual, *UNIT, 'p','l','h']
                if info['sprint']:
                    actions.append('R')
                if not info['close_control']:
                    actions.append('d')
                arms = {}
                for key in dict.fromkeys(actions):
                    env.set_state(snap)
                    first_lost = False
                    linked = False
                    advanced = False
                    live = True
                    for j in range(WINDOW):
                        button = keys[key] if j == 0 else rows[tick+j]['action']
                        raw = env.step(ids[button])[0][0]
                        live = live and raw['game_mode']==0 and list(raw['score'])==initial['score']
                        if live and not first_lost:
                            side = int(raw['ball_owned_team'])
                            first_lost = side==1
                            if side==0:
                                linked |= int(raw['ball_owned_player']) != info['actor']
                                advanced |= float(raw['ball'][0]) >= initial['ball'][0]+8/54.4
                    after = state(raw,12,fs)
                    if key == usual:
                        assert after == rows[tick+WINDOW]['state']
                    arms[key] = dict(lost=first_lost, retained=bool(live and not first_lost and after['possession'][0]==0),
                        teammate=bool(linked), advanced=bool(advanced), gf=after['score'][0]-initial['score'][0],
                        ga=after['score'][1]-initial['score'][1])
                results.append(dict(seed=game['seed'],tick=tick,usual=usual,info=info,arms=arms))
                env.set_state(snap)
                raw=env.unwrapped.observation()[0]
        finally:
            env.close()
    save(dest,results)
    return results


def main():
    OUT.mkdir(exist_ok=True)
    diagnosis = read(CHAMPION/'carrier-before-first-deep-loss.json')['challenger']
    files = {stage: sorted(CHAMPION.glob(stage+'-*/challenger/match-*.json')) for stage in ('screen','confirmation')}
    paths = {int(p.stem[6:]):p for ps in files.values() for p in ps}
    coverage = []
    for e in diagnosis:
        g = load_match(paths[e['seed']])
        times = [t for t in range(e['first'],e['last']+1) if cue(g['decisions'],t)]
        coverage.append(dict(seed=e['seed'],opportunities=len(times),ticks_before_last=e['last']-times[0] if times else None))
    frozen_json(OUT/'design.json',dict(seconds=WINDOW/10,coverage=coverage,
        method='Eligible on the fourth consecutive controlled observation with our sheet clean and the ball in our half. Their closest defender must be within five metres now and within 2.75 m now or at the four-tick linear projection. Select up to five openings in each independent fixture without looking at future play. Fork the original button, eight headings, three passes, available sprint release and dribble. Keep all subsequent recorded commands identical for three seconds and verify each original endpoint. These are physical alternatives only.'))
    report = {}
    for group, ps in files.items():
        with ProcessPoolExecutor(2) as pool:
            events = [r for batch in pool.map(run,ps) for r in batch]
        ordinary = Counter()
        differences = {}
        for r in events:
            base = r['arms'][r['usual']]
            ordinary.update(base)
            for k,v in r['arms'].items():
                counts = differences.setdefault(k,Counter())
                counts['eligible'] += 1
                counts.update({name:int(value)-int(base[name]) for name,value in v.items()})
        report[group] = dict(positions=len(events), usual=ordinary, per_button_delta=differences,
            losses_preventable_by_one_tested_button=sum(r['arms'][r['usual']]['lost'] and any(not a['lost'] for a in r['arms'].values()) for r in events))
        save(OUT/'physical-results.json',report)
        print(group, len(events), ordinary, flush=True)


if __name__ == '__main__':
    main()
