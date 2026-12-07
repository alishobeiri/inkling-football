"""Replay both recorded defenses and measure geometry at the receiving player's actual shot."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from audit_contested_first_touches import sources
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from lead_reception import ahead, unit
from match_store import load_match, save
from measure_first_touch_kick_window import observe
from play_crowded_warning import read
from replay_wide_delivery_decisions import RESULTS
from shot_preparation import metres


def segment_gap(point, start, end):
    dx, dy = end[0]-start[0], end[1]-start[1]
    along = ((point[0]-start[0])*dx+(point[1]-start[1])*dy)/max(.001, dx*dx+dy*dy)
    clipped = max(0, min(1, along))
    return dist(point, (start[0]+clipped*dx, start[1]+clipped*dy))


def measure(path_and_group):
    path, group = path_and_group
    cases = read(RESULTS / group / path.name.replace('match-', 'seed-'))['records']
    if not cases:
        return []
    api = observe()
    from football_loop import state
    game = load_match(path)
    rows = game['decisions']
    records = []
    with simulator_slot(), TemporaryDirectory() as tmp:
        env, keys, ids = setup(game, path)
        try:
            api.football_audit_reset_pose()
            raw = env.reset()[0]
            cursor = 0
            for case in sorted(cases, key=lambda r:r['tick']):
                tick = case['tick']
                for row in rows[cursor:tick]:
                    raw = env.step(ids[row['action']])[0][0]
                cursor = tick
                initial = rows[tick]['state']
                assert state(raw, 12, game['features']) == initial
                snapshot = env.get_state()
                target = case['prediction']['target']
                receiver = case['prediction']['receiver']
                shoulder = ahead(target, unit(-54.4-target[0], -target[1]), 2.4)
                current = metres(initial['ours'][initial['active']])
                item = dict(seed=game['seed'], tick=tick, receiver=receiver,
                    starting_shoulder_m=round(dist(current, shoulder), 2),
                    starting_central_lane_m=round(segment_gap(current, target, (-54.4,0)), 2), arms={})
                for arm, result in case['arms'].items():
                    env.set_state(snapshot)
                    path_log = Path(tmp) / f'{tick}-{arm}.log'
                    assert api.football_audit_open(bytes(path_log)) == 0
                    states = [initial]
                    for j, key in enumerate(result['buttons']):
                        api.football_audit_step(j)
                        raw = env.step(ids[keys[key]])[0][0]
                        states.append(state(raw, 12, game['features']))
                    api.football_audit_open(None)
                    assert state_hash(states[-1]) == result['end']
                    touches = [list(map(int,line.split()[1:])) for line in path_log.read_text().splitlines()
                               if line.startswith('T ')]
                    record = dict(scored=result['ga'], received=False)
                    for step, ms, team, shirt, animation, kind in touches:
                        if team != 1 or shirt != receiver:
                            break
                        if any(s['mode'] != 'normal' or s['score'] != initial['score'] for s in states[:step+1]):
                            break
                        record['received'] = True
                        if animation not in (7,8):
                            continue
                        s, after = states[step:step+2]
                        origin = metres(s['ball'])
                        velocity = metres(after['ball_direction'])
                        striker = metres(s['theirs'][shirt])
                        body = metres(s['ours'][s['active']])
                        record.update(shot_tick=step, active=s['active'],
                            active_to_striker_m=round(dist(striker, body),2),
                            first_time=touches[0][0]==step and touches[0][1]==ms)
                        if velocity[0] < -.15 and origin[0] > -54.4:
                            end_y = origin[1]+(-54.4-origin[0])*velocity[1]/velocity[0]
                            record.update(initial_aim_y_m=round(end_y,2),
                                active_to_flight_line_m=round(segment_gap(body, origin, (-54.4, end_y)),2))
                        break
                    item['arms'][arm] = record
                records.append(item)
                env.set_state(snapshot)
                raw = env.unwrapped.observation()[0]
        finally:
            api.football_audit_open(None)
            api.football_audit_reset_pose()
            env.close()
    return records


def main():
    jobs = [(p, group) for group, paths in sources().items() for p in paths]
    with ProcessPoolExecutor(3) as pool:
        records = [r for batch in pool.map(measure,jobs) for r in batch]
    assert len(records) == read(RESULTS / 'outcomes.json')['totals']['usual']['positions']
    summaries = {}
    for arm in ('usual','read'):
        shots = [(r, r['arms'][arm]) for r in records if 'shot_tick' in r['arms'][arm]]
        aimed = [(r, s) for r, s in shots if 'initial_aim_y_m' in s and abs(s['initial_aim_y_m'])<=3.7]
        counts = Counter(direct_shots=len(shots), first_time=sum(s['first_time'] for _,s in shots),
            aimed_inside_posts=len(aimed), active_over_3m_from_flight_line=sum(s['active_to_flight_line_m']>3 for _,s in aimed))
        summaries[arm] = dict(counts=counts,
            median_s_to_strike=median([s['shot_tick']/10 for _,s in shots]) if shots else None,
            median_release_to_shoulder_m=median([r['starting_shoulder_m'] for r,_ in aimed]) if aimed else None,
            median_release_to_central_lane_m=median([r['starting_central_lane_m'] for r,_ in aimed]) if aimed else None)
    save(RESULTS / 'shooting-lanes.json', dict(summary=summaries, records=records))
    print(summaries, flush=True)


if __name__ == '__main__':
    main()
