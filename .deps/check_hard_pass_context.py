"""Keep the same player and buttons, vary only whether the likely pass destination is shown."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_contested_first_touches import PARENT
from collect_hard_context_examples import OUT, folders
from hard_demonstration_read import SYSTEM, briefing
from hard_pass_context import show_routes
from match_store import load_match, save
from phase_controls import prompt_keys
from play_crowded_warning import read
from sampling_protocol import displayed_keys
from test_counterattack_outlet_context import cached_player


def main():
    first = read(OUT / 'hosted-held-choices.json')['decisions']
    cfg = dict(read(OUT / 'model.json'), system=SYSTEM, interval=1, cooldown=0, margin=1.5)
    cases = []
    for path in folders()['test']:
        game = load_match(path)
        game['features']['hard_game_read'] = cfg
        for row in first:
            if row['seed'] != game['seed']:
                continue
            tick = row['tick']
            text, tag = briefing(game, tick, row['original'])
            state = game['decisions'][tick]['state']
            context, routes = show_routes(text, state, tag)
            if not routes:
                continue
            assert context != text and set(displayed_keys(context, prompt_keys(SYSTEM))) == set(tag['options'])
            cases.append((row, context, routes, state['ball'][0] < 0))
    cache = cached_player(PARENT)
    try:
        def choose(item):
            row, context, routes, own_half = item
            selected = cache.choose(context, SYSTEM)
            assert selected in row['options']
            return dict(**row, with_destinations=selected, routes=routes, own_half=own_half)

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(choose, cases))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    counts = {}
    for field in ('selected', 'with_destinations'):
        c = Counter()
        for row in results:
            key = row[field]
            r = row['routes'].get(key)
            c.update(positions=1, chose_pass=bool(r), chose_lob=key == 'h',
                     lob_toward_keeper=bool(key == 'h' and r and r['shirt'] == 0),
                     own_half_backward_lob=bool(key == 'h' and r and r['gain'] < 0 and row['own_half']),
                     pass_to_potentially_offside_receiver=bool(r and r['offside']),
                     forward_pass_to_onside_receiver=bool(r and r['gain'] > 0 and not r['offside']))
        counts[field] = c
    save(OUT / 'destination-held-choices.json', dict(summary=counts, cases=results))
    print(counts, flush=True)


if __name__ == '__main__':
    main()
