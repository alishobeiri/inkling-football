"""Find the first concession in distinct new hard fixtures played by the retained player."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from bootstrap_support_role import wait
from classify_regains_before_conceding import inspect
from match_store import load_match, save
from play_regain_return_matches import LIVE
from finish_regain_pass_or_carry import OUT


def first_concession(path):
    game=load_match(path)
    goals=inspect(path) if game['score'][1] else []
    result=dict(seed=game['seed'],score=game['score'],first=goals[0] if goals else None)
    if goals:
        event=goals[0]
        state=game['decisions'][event['origin_tick']]['state']
        event.update(origin_action=game['decisions'][event['origin_tick']]['action'],
                     origin_x=round(float(state['ball'][0])*54.4,1))
    return result


def main():
    games=[]
    for trial in ('recurring','while-level-or-behind'):
        root=LIVE/trial
        for i in (1,2):wait(root/f'screen-{i}/current/verified-decisions.json')
        paths=sorted(root.glob('screen-*/current/match-*.json'))
        assert len(paths)==40
        with ProcessPoolExecutor(2) as pool:games.extend(pool.map(first_concession,paths))
    assert len({g['seed'] for g in games})==80
    events=[g['first'] for g in games if g['first']]
    losses=[e for e in events if e['origin']=='own_half_turnover']
    result=dict(games=len(games),clean_sheets_lost=len(events),first_concession_origin=Counter(e['origin'] for e in events),
                first_concession_before_minute_22_5=sum(e['tick']<750 for e in events),
                own_half_loss_actions=Counter(e['origin_action'] for e in losses),
                own_half_loss_prior_owner=Counter(e['prior_owner'] for e in losses),
                losses_within_half_a_second_of_control=sum(e['ticks']<=5 for e in losses),
                all_fixtures=games)
    save(OUT/'first-concessions-in-new-fixtures.json',result)
    print({k:v for k,v in result.items() if k!='all_fixtures'},flush=True)


if __name__=='__main__':main()
