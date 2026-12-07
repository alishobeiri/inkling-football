"""Measure the next eight seconds after an actual hard-game suggestion on the same native state."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from collect_hard_context_examples import OUT as STUDY, folders
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_demonstration_read import SYSTEM, reconsider
from lead_contact_policy import decide
from match_store import load_match, save
from play_crowded_warning import read
from sampling_protocol import defense_sampler, policy_id
from test_counterattack_outlet_context import cached_player

OUT = STUDY / 'eight-seconds-after-a-choice'
HORIZON = 80


def measures(states, initial):
    final = states[-1]
    in_play = []
    for s in states:
        if s['mode'] != 'normal' or s['score'] != initial['score']:
            break
        in_play.append(s)
    return dict(goals_for=final['score'][0] - initial['score'][0],
                goals_against=final['score'][1] - initial['score'][1],
                our_possession_ticks=sum(s['possession'][0] == 0 for s in in_play),
                their_possession_ticks=sum(s['possession'][0] == 1 for s in in_play),
                our_box_entry=any(s['possession'][0] == 0 and s['ball'][0] > .7 and abs(s['ball'][1]) < .24 for s in in_play),
                their_box_entry=any(s['possession'][0] == 1 and s['ball'][0] < -.7 and abs(s['ball'][1]) < .24 for s in in_play))


def engine(path, group):
    from football_loop import state
    g = load_match(path)
    rows, features, seed = g['decisions'], g['features'], g['seed']
    options = dict(read(STUDY / 'model.json'), system=SYSTEM, margin=1.5, interval=1, cooldown=0)
    comparing_passes = group in ('basic-pass', 'destination-pass')
    if comparing_passes:
        held = read(STUDY / 'destination-held-choices.json')['cases']
    else:
        held = read(STUDY / 'hosted-held-choices.json')['decisions']
    eligible = [r for r in held if r['seed'] == seed and r['tick'] + HORIZON < len(rows)]
    Random(seed + 19433).shuffle(eligible)
    by_side = defaultdict(list)
    for r in eligible:
        side = rows[r['tick']]['state']['possession'][0]
        if len(by_side[side]) < 2:
            by_side[side].append(r)
    selected_cases = eligible if comparing_passes else [r for phase in by_side.values() for r in phase]
    cases = sorted(selected_cases, key=lambda r: r['tick'])
    checkpoint = (path.parent / 'sampler-checkpoint.txt').read_text().strip()
    db = sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro', uri=True)

    @lru_cache(maxsize=8192)
    def ask(system, text):
        policy = policy_id(defense_sampler(features, system, checkpoint), system)
        hit = db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?', (policy, text)).fetchone()
        if hit:
            return json.loads(hit[0])['key']
        print(json.dumps([system, text]), flush=True)
        return json.loads(input())

    def choose(prompt):
        return ask(prompt[0]['content'], prompt[1]['content'])

    records = []
    try:
        with simulator_slot():
            env, keys, ids = setup(g, path)
            try:
                raw = env.reset()[0]
                cursor = 0
                for case in cases:
                    tick = case['tick']
                    expected_key = case['with_destinations'] if group == 'destination-pass' else case['selected']
                    for r in rows[cursor:tick]:
                        raw = env.step(ids[r['action']])[0][0]
                    cursor = tick
                    initial = rows[tick]['state']
                    assert state(raw, 12, features) == initial
                    snap = env.get_state()
                    history = rows[:tick]
                    player = dict(g, decisions=history, features=dict(features, hard_game_read=options))
                    observed = []
                    buttons = []
                    for j in range(tick, tick + HORIZON):
                        s = state(raw, 12, features)
                        r = dict(frame=j, state=s)
                        history.append(r)
                        key = decide(player, j, choose)
                        if j == tick:
                            assert key == case['original']
                            def first_choice(prompt):
                                if group == 'destination-pass':
                                    from hard_pass_context import show_routes
                                    text, forecasts = show_routes(prompt[1]['content'], s, r['hard_game_read'])
                                    assert forecasts == case['routes']
                                    return ask(prompt[0]['content'], text)
                                return choose(prompt)
                            key = reconsider(player, j, key, first_choice)
                            assert key == expected_key
                        r.update(reply=key, action=keys[key])
                        buttons.append(key)
                        raw = env.step(ids[r['action']])[0][0]
                        after = state(raw, 12, features)
                        if case['original'] == expected_key:
                            assert after == rows[j + 1]['state']
                        observed.append(after)
                    env.set_state(snap)
                    for key, expected in zip(buttons, observed, strict=True):
                        raw = env.step(ids[keys[key]])[0][0]
                        assert state(raw, 12, features) == expected
                    standard = [r['state'] for r in rows[tick + 1:tick + HORIZON + 1]]
                    records.append(dict(seed=seed, tick=tick, side=initial['possession'][0],
                        usual=case['original'], selected=expected_key, expert=case['expert'],
                        baseline=measures(standard, initial), candidate=measures(observed, initial),
                        buttons=''.join(buttons), endpoint=state_hash(observed[-1])))
                    env.set_state(snap)
                    raw = env.unwrapped.observation()[0]
            finally:
                env.close()
    finally:
        db.close()
    save(OUT / group / path.name.replace('match-', 'seed-'), dict(records=records))


def main():
    OUT.mkdir(exist_ok=True)
    paths = folders()['test']
    frozen_json(OUT / 'design.json', dict(horizon_ticks=HORIZON, seeds=[int(p.stem[6:]) for p in paths],
        sampling='Randomly sample up to two eligible positions per possession phase per held-out fixture, without using action agreement or future outcomes. Show the menu once, then resume the usual player. Native replay must reproduce every resulting state. Compare the next eight seconds against the original verified game.'))
    wait(STUDY / 'hosted-held-choices.json')
    cache = cached_player(paths[0].parent)
    try:
        records = collect(paths, 'held', cache, OUT, __file__)
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    result = {}
    for name, group in [('all', records)] + [(label, [r for r in records if r['side'] == side])
                                            for side, label in [(0, 'our_ball'), (1, 'their_ball'), (-1, 'loose')]]:
        arms = {}
        for arm in ('baseline', 'candidate'):
            totals = Counter()
            for record in group:
                totals.update(record[arm])
            arms[arm] = dict(totals)
        result[name] = dict(positions=len(group), changed=sum(r['usual'] != r['selected'] for r in group), **arms)
    save(OUT / 'results.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--engine']:
        engine(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
