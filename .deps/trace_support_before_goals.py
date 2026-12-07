"""Measure how often a covering decision was available in the attack that scored."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from check_second_defender_switch import forecast
from match_store import load_match, save
from review_loft_concessions import origin
from second_defender import offer
from shot_preparation import metres
from study_second_defender import OUT, files


def trace(path):
    game = load_match(path)
    rows = game['decisions'] + [dict(state=game['final_state'])]
    events = []
    for tick in range(1, len(rows)):
        score = rows[tick - 1]['state']['score']
        if rows[tick]['state']['score'][1] == score[1]:
            continue
        start = origin(rows, tick)
        # A fingertip rebound from the keeper can be part of the same attack.
        start_tick = max(0, start['tick'])
        roles, switches, shots = [], [], []
        first_opponent = None
        for j in range(start_tick, tick):
            row = rows[j]
            s = row['state']
            if (s['possession'][0] == 1 and s['mode'] == 'normal'):
                if first_opponent is None:
                    first_opponent = j
                if j + 1 < tick and rows[j + 1]['state']['possession'][0] == -1:
                    v = rows[j + 1]['state']['ball_direction']
                    if v[0] < -.008 and s['ball'][0] < -.55:
                        shots.append(j)
            if offer(rows, j, row['reply'], {}):
                roles.append(j)
            if row['reply'] != 'w' and forecast(rows, j):
                switches.append(j)
        origin_state = rows[start_tick]['state']
        n = origin_state['possession'][1]
        near, age, travel, control = None, None, None, None
        if start['kind'] == 'own_half_turnover':
            t = start_tick
            while t and rows[t-1]['state']['possession'] == [0, n] and rows[t-1]['state']['mode'] == 'normal':
                t -= 1
            recv = rows[t]['state']
            near = min(dist(metres(recv['ours'][n]), metres(p)) for p,on in zip(recv['theirs'], recv['theirs_active']) if on)
            age, travel = start_tick - t + 1, dist(metres(recv['ours'][n]), metres(origin_state['ours'][n]))
            control = recv['active'] == n
        events.append(dict(seed=game['seed'], tick=tick, before=score, first=score[1]==0, origin=start,
                           earliest_carrier=first_opponent, eligible_cover=roles, eligible_switch=switches,
                           potential_shots=shots, touch_ticks=age, distance_run_m=travel,
                           arrival_room_m=near, controlled_at_arrival=control))
    assert len(events) == game['score'][1]
    return events


def main():
    paths = [p for stage in files().values() for p in stage]
    with ProcessPoolExecutor(3) as pool:
        rows = [r for batch in pool.map(trace, paths) for r in batch]
    stats = {}
    for name, sample in [('all', rows), ('first_conceded', [r for r in rows if r['first']])]:
        losses = [r for r in sample if r['origin']['kind']=='own_half_turnover']
        stats[name] = dict(goals=len(sample), origins=Counter(r['origin']['kind'] for r in sample),
            covering_available=sum(bool(r['eligible_cover']) for r in sample),
            switch_available=sum(bool(r['eligible_switch']) for r in sample),
            either_available=sum(bool(r['eligible_cover'] or r['eligible_switch']) for r in sample),
            own_half_by_action=Counter(r['origin']['action'] for r in losses),
            own_half_by_shirt=Counter(r['origin']['shirt'] for r in losses),
            short_touch=sum(r['touch_ticks'] <= 5 for r in losses),
            immediate_pressure=sum(r['arrival_room_m'] < 2 for r in losses))
    save(OUT/'coverage-before-concessions.json', dict(fixtures=len(paths), stats=stats, goals=rows))
    print(stats, flush=True)


if __name__ == '__main__':
    main()
