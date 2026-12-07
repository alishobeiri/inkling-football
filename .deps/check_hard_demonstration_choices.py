"""Ask the deployed Inkling checkpoint about held-out hard positions before playing new fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from audit_contested_first_touches import PARENT
from collect_hard_context_examples import OUT, folders
from hard_demonstration_read import SYSTEM, briefing
from match_store import load_match, save
from phase_controls import prompt_keys
from play_crowded_warning import read
from player_context import ACTION_KEYS
from sampling_protocol import displayed_keys
from test_counterattack_outlet_context import cached_player


def main():
    model = dict(read(OUT / 'model.json'), system=SYSTEM, interval=1, cooldown=0, margin=1.5)
    items = []
    for path in folders()['test']:
        game = load_match(path)
        game['features']['hard_game_read'] = model
        with np.load(OUT / 'test' / (path.stem + '.npz')) as examples:
            for tick, scores in zip(examples['ticks'], examples['logits'], strict=True):
                tick = int(tick)
                row = game['decisions'][tick]
                menu = briefing(game, tick, row['reply'])
                if menu:
                    text, tag = menu
                    assert set(displayed_keys(text, prompt_keys(SYSTEM))) == set(tag['options'])
                    items.append((game['seed'], tick, tag, text, ACTION_KEYS[int(scores.argmax())]))
    cache = cached_player(PARENT)
    try:
        def choose(item):
            seed, tick, tag, text, expert = item
            actual = cache.choose(text, SYSTEM)
            assert actual in tag['options']
            return dict(seed=seed, tick=tick, **tag, expert=expert, selected=actual)

        with ThreadPoolExecutor(4) as pool:
            decisions = list(pool.map(choose, items))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    totals = Counter()
    for row in decisions:
        totals.update(offers=1, used_alternative=row['selected'] == row['alternative'],
                      selected_expert=row['selected'] == row['expert'],
                      usual_expert=row['original'] == row['expert'],
                      alternative_expert=row['alternative'] == row['expert'])
    save(OUT / 'hosted-held-choices.json', dict(totals=totals, decisions=decisions))
    print(dict(totals), flush=True)


if __name__ == '__main__':
    main()
