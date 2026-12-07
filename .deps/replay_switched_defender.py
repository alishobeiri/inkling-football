"""Replay a switch with the current policy or a fresh read by the player actually selected."""
from collections import Counter
from functools import lru_cache
from math import dist, hypot
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from branch_return_run import collect
from check_second_defender_switch import forecast
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from lead_contact_policy import decide
from match_store import load_match, save
from play_crowded_warning import read
from sampling_protocol import MENU_SUFFIX, defense_sampler, policy_id
from shot_preparation import metres
from study_second_defender import OUT as PARENT, files, recovery
from tactical_context import direction

OUT = PARENT / 'react-after-switch'
SYSTEM = ('You just switched defenders. @ is the player the game actually gave you. The ball is loose. '
          'Collect it if reachable or keep the route to our goal protected. Choose one button.' + MENU_SUFFIX)
HORIZON = 150


def handoff(s, target, original, buttons):
    if s['mode'] != 'normal' or s['possession'][0] != -1 or not s['active']:
        return
    ball = metres(s['ball'])
    vx, vy = metres(s['ball_direction'])
    ticks = min(5, 5 / max(.01, hypot(vx, vy)))
    landing = ball[0] + ticks * vx, ball[1] + ticks * vy
    actor = s['active']
    pos = metres(s['ours'][actor])
    key = direction(landing, pos)
    if key == original or dist(pos, landing) < .8:
        return
    options = {original: buttons[original].replace('_', ' '),
               key: buttons[key].replace('_', ' ') + ' to meet the ball'}
    order = list(options)
    if s['steps_left'] % 2:
        order.reverse()
    text = (f'@ is now #{actor}. Before switching, #{target} was best placed for the deflection. '
            f'The ball is now travelling toward a point {dist(pos, landing):.1f} m from @. '
            f'Our goal is {dist(pos, (-54.4, 0)):.0f} m away. '
            + ' | '.join(k + '=' + options[k] for k in order))
    return text, order


def engine(path, stage):
    from football_loop import state
    game = load_match(path)
    rows, features, seed = game['decisions'], game['features'], game['seed']
    candidate_ticks = [(i, tag) for i in range(1, len(rows)-HORIZON)
                       if rows[i]['reply'] != 'w' and (tag := forecast(rows, i))]
    records = []
    dest = OUT / stage / path.name.replace('match-', 'seed-')
    if not candidate_ticks:
        save(dest, dict(records=records))
        return
    Random(seed + 301381).shuffle(candidate_ticks)
    selected = [candidate_ticks[0]]
    for i, tag in candidate_ticks[1:]:
        if abs(i-selected[0][0]) >= HORIZON:
            selected.append((i, tag))
            break
    cp = (path.parent / 'sampler-checkpoint.txt').read_text().strip()
    db = sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro', uri=True)
    @lru_cache(maxsize=8192)
    def ask(system, text):
        pol = policy_id(defense_sampler(features, system, cp), system)
        hit = db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?', (pol, text)).fetchone()
        if hit:
            return json.loads(hit[0])['key']
        print(json.dumps([system, text]), flush=True)
        return json.loads(input())
    def choose(msg):
        return ask(msg[0]['content'], msg[1]['content'])
    try:
        with simulator_slot():
            env, keys, ids = setup(game, path)
            try:
                obs = env.reset()[0]
                cursor = 0
                for start, tag in sorted(selected):
                    for row in rows[cursor:start]:
                        obs = env.step(ids[row['action']])[0][0]
                    initial = rows[start]['state']
                    assert state(obs, 12, features) == initial
                    snap = env.get_state()
                    cursor = start
                    arms = {}
                    question = None
                    for name in ('ordinary', 'switch', 'switch_then_read'):
                        env.set_state(snap)
                        obs = env.unwrapped.observation()[0]
                        history = rows[:start]
                        live = dict(game, decisions=history)
                        keys_played, states = [], []
                        for offset in range(HORIZON):
                            t = start + offset
                            s = state(obs, 12, features)
                            if name == 'ordinary':
                                assert s == rows[t]['state']
                                k = rows[t]['reply']
                            else:
                                row = dict(frame=t, state=s)
                                history.append(row)
                                k = decide(live, t, choose)
                                if offset == 0:
                                    assert k == rows[t]['reply']
                                    k = 'w'
                                if offset == 1 and name == 'switch_then_read':
                                    if s['active'] != tag['actor']:
                                        question = handoff(s, tag['target'], k, keys)
                                    if question:
                                        text, options = question
                                        k = ask(SYSTEM, text)
                                        assert k in options
                                    if k == arms['switch']['buttons'][1]:
                                        arms[name] = arms['switch']
                                        break
                                row.update(reply=k, action=keys[k])
                            obs = env.step(ids[keys[k]])[0][0]
                            keys_played.append(k)
                            states.append(state(obs, 12, features))
                        if name in arms:
                            continue
                        end = states[-1]
                        if name == 'ordinary':
                            assert end == rows[start+HORIZON]['state']
                        else:
                            env.set_state(snap)
                            for k in keys_played:
                                obs = env.step(ids[keys[k]])[0][0]
                            assert state(obs, 12, features) == end
                        arms[name] = dict(buttons=''.join(keys_played), end_hash=state_hash(end),
                            active_after=states[0]['active'], gf=end['score'][0]-initial['score'][0],
                            ga=end['score'][1]-initial['score'][1],
                            **recovery(states[:50], initial['score'], dict(actor=tag['target'], challenger=tag['actor'])))
                    records.append(dict(seed=seed, tick=start, tag=tag, arms=arms,
                                        context=question[0] if question else None))
                    env.set_state(snap)
                    obs = env.unwrapped.observation()[0]
            finally:
                env.close()
    finally:
        db.close()
    save(dest, dict(records=records))


def main():
    OUT.mkdir(exist_ok=True)
    fs = files()
    frozen_json(OUT/'design.json', dict(horizon=HORIZON, stages=['validation', 'confirmation'], system=SYSTEM,
        method='Two randomly selected nonoverlapping deflections per hard fixture. Compare the ordinary button, a single native switch, and that exact same switch followed by one live prompt to the actual new outfielder if the ball is still loose and a different movement can reach it. On every later tick Inkling independently reacts to each arm. Inspect secure regains at five seconds, and goals at fifteen seconds.'))
    path = fs['validation'][0].parent
    cache = DecisionCache(CACHE, '', (path/'sampler-checkpoint.txt').read_text().strip())
    cfg = read(path/'features.json')['passing_target_comparison']
    for n in ('hard_defense_rl', 'receipt_outlet'):
        if cp := cfg.get(n, {}).get('sampler'):
            system = cfg[n+'_system']
            cache.specialists[system] = DecisionCache(CACHE, system, cp)
    try:
        for stage in ('validation', 'confirmation'):
            rs = collect(fs[stage], stage, cache, OUT, __file__)
            totals = {name: {k:sum(r['arms'][name][k] for r in rs) for k in ('regained','secured','gf','ga','by_support')}
                      for name in ('ordinary','switch','switch_then_read')}
            report = dict(fixtures=len(fs[stage]), positions=len(rs), totals=totals,
                          exact=sum(r['arms']['switch']['active_after']==r['tag']['target'] for r in rs),
                          offered=sum(bool(r['context']) for r in rs),
                          changed=sum(r['arms']['switch']['buttons'][1]!=r['arms']['switch_then_read']['buttons'][1] for r in rs))
            save(OUT/(stage+'.json'), report)
            print(stage, report, flush=True)
    finally:
        cache.db.close()
        for client in cache.specialists.values():
            client.db.close()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--engine']:
        engine(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
