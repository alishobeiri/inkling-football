"""Reproduce contested-touch branches and measure the first contact and sustained possession."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from collect_contested_touch_directions import OUT as PREVIOUS, PARENT, fixtures
from compare_clean_defenses import frozen_json
from contested_touch_direction import observe as opportunity
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from measure_first_touch_kick_window import observe as open_observer, phase
from play_crowded_warning import read
from qualify_inkling import file_hash
from short_pass_projection import UNIT
from study_second_defender import LEDGER

OUT = LEDGER / 'winning-the-first-touch'
HORIZON = 12


def sources():
    prior = {name: fixtures(name) for name in ('screen', 'confirmation')}
    fresh = []
    for folder in sorted((PREVIOUS / 'fresh').glob('screen-*/current')):
        assert file_hash(folder / 'features.json') == file_hash(PARENT / 'features.json')
        verified = read(folder / 'verified-decisions.json')
        assert len(verified) == 20 and all(row['verified_decisions'] == 3001 for row in verified)
        fresh.extend(folder / f"match-{row['seed']}.json" for row in verified)
    assert len(fresh) == 40
    return {**prior, 'new': fresh}


def opportunities(rows, seed, archived):
    chosen = list(archived)
    ticks = [i for i, row in enumerate(rows[:-HORIZON]) if opportunity(row['state'], row['reply'])]
    Random(721579 + seed).shuffle(ticks)
    for tick in ticks:
        if all(abs(other - tick) >= 30 for other in chosen):
            chosen.append(tick)
            if len(chosen) >= 18:
                break
    return sorted(chosen)


def touches(log):
    events = []
    for line in log.read_text().splitlines():
        tag, *fields = line.split()
        if tag == 'T':
            tick, clock, side, shirt, animation, touch = map(int, fields)
            events.append([tick + 1, clock, side, shirt, animation, touch])
    return events


def scan(job):
    group, path = job
    dest = OUT / group / path.name
    if dest.exists():
        return
    api = open_observer()
    from football_loop import state
    game = load_match(path)
    rows, features, seed = game['decisions'], game['features'], game['seed']
    archived = {}
    if group != 'new':
        records = read(PREVIOUS / group / f'seed-{seed}.json')['records']
        archived = {r['tick']: r for r in records}
    records = []
    with TemporaryDirectory() as tmp, simulator_slot():
        log = Path(tmp) / 'touch.log'
        env, keys, ids = setup(game, path)
        try:
            api.football_audit_reset_pose()
            raw = env.reset()[0]
            cursor = 0
            for tick in opportunities(rows, seed, archived):
                for row in rows[cursor:tick]:
                    raw = env.step(ids[row['action']])[0][0]
                s = rows[tick]['state']
                assert state(raw, 12, features) == s
                snap, cursor = env.get_state(), tick
                original = rows[tick]['reply']
                observed = opportunity(s, original)
                animation = phase(api, s['active'])
                arms = {}
                for key in dict.fromkeys((original, *UNIT)):
                    env.set_state(snap)
                    assert phase(api, s['active']) == animation
                    if tick in archived:
                        stored = archived[tick]['arms'][key]
                        buttons = stored['buttons']
                    else:
                        buttons = key + ''.join(r['reply'] for r in rows[tick+1:tick+HORIZON])
                    assert buttons[0] == key
                    sides = []
                    assert api.football_audit_open(bytes(log)) == 0
                    try:
                        for step, button in enumerate(buttons):
                            api.football_audit_step(step)
                            raw = env.step(ids[keys[button]])[0][0]
                            # A stopped phase cannot count as an open-play recovery.
                            live = raw['game_mode'] == 0 and list(raw['score']) == s['score']
                            side = int(raw['ball_owned_team']) if live else -2
                            sides.append(side)
                        end = state(raw, 12, features)
                        if tick in archived:
                            assert state_hash(end) == stored['end_hash']
                        if key == original:
                            assert end == rows[tick + len(buttons)]['state']
                    finally:
                        api.football_audit_open(None)
                    events = touches(log)
                    arms[key] = dict(sides=sides, first=events[0] if events else None)
                records.append(dict(tick=tick, seed=seed, original=original, reactive=tick in archived,
                                    observed=observed, animation=animation, arms=arms))
                env.set_state(snap)
                raw = env.unwrapped.observation()[0]
        finally:
            api.football_audit_open(None)
            api.football_audit_reset_pose()
            env.close()
    save(dest, records)


def control(arm, horizon):
    return int(all(v == 0 for v in arm['sides'][horizon-3:horizon]))


def summarize(group):
    rows = [r for path in sorted((OUT / group).glob('match-*.json')) for r in read(path)]
    result = {}
    for subset, records in [('all', rows), ('reactive', [r for r in rows if r['reactive']])]:
        counts = Counter()
        for r in records:
            arms = r['arms']
            base = arms[r['original']]
            def who(a):
                return tuple(a['first'][2:4]) if a['first'] and a['first'][0] <= 8 else None
            counts.update(positions=1, branches=len(arms), physical_first_player_can_change=len({who(a) for a in arms.values()}) > 1)
            for h in (5, 8, 12):
                usual = control(base, h)
                alternatives = [control(a, h) for a in arms.values()]
                counts[f'controlled_at_{h}'] += usual
                counts[f'could_gain_at_{h}'] += max(alternatives) - usual
                counts[f'could_lose_at_{h}'] += usual - min(alternatives)
        result[subset] = counts
    return result


def main():
    groups = sources()
    assert len({p.name for paths in groups.values() for p in paths}) == 120
    OUT.mkdir(exist_ok=True)
    for group in groups:
        (OUT / group).mkdir(exist_ok=True)
    frozen_json(OUT / 'design.json', dict(parent=file_hash(PARENT/'features.json'),
        fixtures={g: [p.name for p in paths] for g, paths in groups.items()},
        method='Use eligibility at the decision only. Add non-overlapping seeded chances to the original contested touches, at least three seconds apart, up to eighteen per fixture. The 194 previously archived starts use actual reactive Inkling buttons for two seconds and require every alternative to match its earlier terminal hash. Extra physical probes hold subsequent recorded controls fixed for twelve ticks and verify each ordinary end state. Record the first native contact and the ownership trace. Train paired action differences on screen and new fixtures only. Reserve confirmation fixtures for checking. Only complete independent matches count for the selection decision.'))
    jobs = [(g, p) for entry in zip(*groups.values(), strict=True) for g, p in zip(groups, entry, strict=True)]
    with ProcessPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(scan, jobs, chunksize=1), 1):
            if i % 20 == 0:
                print(f'Replayed {i}/{len(jobs)} matches', flush=True)
    summary = {g: summarize(g) for g in groups}
    save(OUT / 'first-touch-audit.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
