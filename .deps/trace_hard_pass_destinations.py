"""Check the actual kick, target and next contact after an Inkling pass decision."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from bootstrap_support_role import wait
from collect_hard_context_examples import folders
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from measure_delivery_alternatives import FUNCTIONS
from measure_first_touch_kick_window import observe
from offside_attempt import initial_request
from play_crowded_warning import read
from replay_hard_game_choices import HORIZON, OUT
from verify_forward_outlet_contacts import contacts


def trace(path):
    out = OUT / 'physical-pass-destinations' / path.name
    if out.exists():
        return read(out)
    groups = ('basic-pass', 'destination-pass')
    data = [read(OUT / group / path.name.replace('match-', 'seed-'))['records'] for group in groups]
    pairs = list(zip(*data, strict=True))
    g = load_match(path)
    rows = g['decisions']
    records = []
    api = observe()
    from football_loop import state
    with simulator_slot(), TemporaryDirectory() as tmp:
        env, keys, ids = setup(g, path)
        try:
            api.football_audit_reset_pose()
            raw = env.reset()[0]
            cursor = 0
            for pair in pairs:
                tick = pair[0]['tick']
                assert tick == pair[1]['tick']
                for r in rows[cursor:tick]:
                    raw = env.step(ids[r['action']])[0][0]
                cursor = tick
                start = rows[tick]['state']
                assert state(raw, 12, g['features']) == start
                snap = env.get_state()
                record = dict(seed=g['seed'], tick=tick, fresh=initial_request(rows, tick), arms={})
                for name, arm in zip(groups, pair, strict=True):
                    button = arm['selected']
                    if button not in FUNCTIONS:
                        record['arms'][name] = dict(button=button)
                        continue
                    env.set_state(snap)
                    log = Path(tmp) / 'contacts'
                    assert api.football_audit_open(bytes(log)) == 0
                    live = HORIZON
                    ball = []
                    for j, key in enumerate(arm['buttons']):
                        api.football_audit_step(j)
                        raw = env.step(ids[keys[key]])[0][0]
                        ball.append((54.4 * float(raw['ball'][0]), 54.4 * float(raw['ball_direction'][0])))
                        if raw['game_mode'] != 0 or list(raw['score']) != start['score']:
                            live = min(j + 1, live)
                    api.football_audit_open(None)
                    assert state_hash(state(raw, 12, g['features'])) == arm['endpoint']
                    events = contacts(log, start['active'], live, FUNCTIONS[button])
                    kick, nxt = events['kick'], events['after_kick']
                    details = dict(button=button, kick=kick, next_touch=nxt)
                    if kick:
                        j = kick['tick']
                        details.update(backward_flight=ball[j][1] < -.35,
                            intervening_other_kick=any(k in 'phls' and k != button for k in arm['buttons'][1:j+1]))
                    if nxt:
                        details['next_x_m'] = round(ball[nxt['tick']][0], 1)
                    record['arms'][name] = details
                if pair[0]['selected'] == pair[1]['selected']:
                    assert record['arms'][groups[0]] == record['arms'][groups[1]]
                records.append(record)
                env.set_state(snap)
                raw = env.unwrapped.observation()[0]
        finally:
            api.football_audit_open(None)
            api.football_audit_reset_pose()
            env.close()
    save(out, records)
    return records


def main():
    wait(OUT / 'pass-destinations.json')
    (OUT / 'physical-pass-destinations').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        records = [row for batch in pool.map(trace, folders()['test']) for row in batch]
    summary = {}
    for group in ('basic-pass', 'destination-pass'):
        c = Counter()
        for r in records:
            a = r['arms'][group]
            if a['button'] not in FUNCTIONS:
                continue
            c.update(pass_requests=1, fresh_requests=r['fresh'], kicks_observed=a['kick'] is not None)
            if not (r['fresh'] and a['kick'] and not a['intervening_other_kick']):
                continue
            nxt = a['next_touch']
            c.update(fresh_kicks=1, fresh_lobs=a['button']=='h', backward_lobs=a['button']=='h' and a['backward_flight'],
                     intended_keeper=a['kick']['target']==0,
                     teammate_next=bool(nxt and nxt['side']==0), opponent_next=bool(nxt and nxt['side']==1),
                     opponent_next_our_half=bool(nxt and nxt['side']==1 and a['next_x_m']<0))
        summary[group] = c
    save(OUT / 'physical-pass-report.json', dict(positions=len(records), summary=summary))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
