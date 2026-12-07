"""Trace every concession in the new incumbent fixtures to the preceding change of possession."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from match_store import load_match, save
from play_counterattack_assignment import INITIAL
from fit_counterattack_exposure import OUT
from review_loft_concessions import origin
from shot_preparation import metres


def inspect(path):
    g = load_match(path)
    rows = g['decisions'] + [dict(state=g['final_state'])]
    goals = []
    for tick in range(1, len(rows)):
        prior = rows[tick - 1]['state']['score']
        if rows[tick]['state']['score'][1] == prior[1]:
            continue
        previous = origin(rows, tick)
        end = previous['tick']
        goal = dict(seed=g['seed'], tick=tick, score_before=prior, origin=previous['kind'], origin_tick=end)
        if previous['kind'] == 'own_half_turnover':
            player = rows[end]['state']['possession'][1]
            start = end
            while start and rows[start - 1]['state']['possession'] == [0, player] and rows[start - 1]['state']['mode'] == 'normal':
                start -= 1
            s = rows[start]['state']
            before = 'unknown'
            for j in range(start - 1, -1, -1):
                z = rows[j]['state']
                if z['score'] != prior or z['mode'] != 'normal':
                    before = 'restart'
                    break
                if z['possession'][0] != -1:
                    before = ('opponent' if z['possession'][0] == 1 else
                              'same player' if z['possession'][1] == player else 'teammate')
                    break
            rivals = [metres(p) for on, p in zip(s['theirs_active'], s['theirs']) if on]
            goal.update(player=player, ticks=end-start+1, prior_owner=before,
                        controlled=s['active'] == player, room_m=round(min(dist(metres(s['ours'][player]), p) for p in rivals), 2),
                        first_button=rows[start]['reply'], last_button=rows[end]['reply'])
        goals.append(goal)
    assert len(goals) == g['score'][1]
    return goals


def main():
    paths = sorted(INITIAL.glob('screen-*/current/match-*.json'))
    assert len(paths) == len({p.name for p in paths}) == 40
    with ProcessPoolExecutor(3) as pool:
        goals = [g for result in pool.map(inspect, paths) for g in result]
    own = [g for g in goals if g['origin'] == 'own_half_turnover']
    brief = [g for g in own if g['ticks'] <= 5]
    report = dict(matches=len(paths), goals=len(goals), origins=Counter(g['origin'] for g in goals),
                  own_half_losses=len(own), own_half_controls_at_most_half_second=len(brief),
                  brief_prior_owner=Counter(g['prior_owner'] for g in brief), events=goals)
    save(OUT / 'fresh-concession-origins.json', report)
    print({k: v for k,v in report.items() if k != 'events'})


if __name__=='__main__':
    main()
