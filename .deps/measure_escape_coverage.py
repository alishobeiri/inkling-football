"""Measure how many observed own-half losses the first-touch turn could actually reach."""
from concurrent.futures import ProcessPoolExecutor

from first_touch_escape_lane import offer
from finish_regain_pass_or_carry import OUT
from match_store import load_match,save
from play_crowded_warning import read
from play_regain_return_matches import LIVE


def inspect(job):
    game,path=job
    rows=load_match(path)['decisions'];event=game['first']
    eligible=[i for i,r in enumerate(rows) if offer(rows,i,r['reply'])]
    reached=False
    if event and event['origin']=='own_half_turnover':
        end=event['origin_tick'];start=end-event['ticks']+1
        reached=any(start<=i<=end for i in eligible)
    return dict(seed=game['seed'],opportunities=len(eligible),origin=event['origin'] if event else None,
                reached_last_possession=reached)


def main():
    audit=read(OUT/'first-concessions-in-new-fixtures.json')
    paths={int(f.stem[6:]):f for name in ('recurring','while-level-or-behind')
           for f in (LIVE/name).glob('screen-*/current/match-*.json')}
    inputs=[(g,paths[g['seed']]) for g in audit['all_fixtures']]
    with ProcessPoolExecutor(2) as pool:rows=list(pool.map(inspect,inputs))
    result=dict(fixtures=len(rows),fixtures_with_an_offer=sum(r['opportunities']>0 for r in rows),
                offers=sum(r['opportunities'] for r in rows),
                own_half_origins=sum(r['origin']=='own_half_turnover' for r in rows),
                reachable_on_last_possession=sum(r['reached_last_possession'] for r in rows))
    save(OUT/'first-touch-turn-coverage.json',dict(summary=result,fixtures=rows));print(result,flush=True)


if __name__=='__main__':main()
