"""Audit what the new movement estimates can change and extend the verified active-player record."""
from collections import Counter

from collect_contested_touch_directions import OUT,PARENT
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from qualify_inkling import file_hash
from report_counterattack_cost import verified_fixtures
from study_second_defender import LEDGER
from test_contested_touch_ranking import objective,samples


def main():
    decision=read(OUT/'decision.json');ledger=read(LEDGER/'selection.json')
    old=read(PARENT.parents[2]/'selected-hard-series.json')
    active=LEDGER/ledger['player'];assert active in (PARENT,OUT/'player')
    digest=file_hash(active/'features.json')
    incumbent=active==PARENT
    if incumbent:assert old['feature_sha256']==digest
    cohorts=old['cohorts'].copy() if incumbent else {}
    arm='current' if incumbent else 'challenger'
    for name in decision['stages']:
        source=read(OUT/'fresh'/f'{name}.json')
        expected={r['seed']:r[arm] for r in source['pairs']}
        cohorts['contested_touch_direction_'+name]=verified_fixtures(OUT/'fresh',name,arm,digest,expected)
    fixtures=[r for g in cohorts.values() for r in g];assert len({r['seed'] for r in fixtures})==len(fixtures)
    series=dict(fixtures=len(fixtures),feature_sha256=digest,totals=score_totals([r['score'] for r in fixtures]),cohorts=cohorts)
    rows={(r['seed'],r['tick']):r for r in samples('confirmation')};counts=Counter()
    for a in read(OUT/'held-out-choices.json'):
        r=rows[a['seed'],a['tick']];vs=[objective(r,k) for k in r['arms']];v=objective(r,r['original']);d=objective(r,a['picked'])-v
        counts.update(situations=1,could_improve=max(vs)>v,could_worsen=min(vs)<v,
            no_option_changes_score=len(set(vs))==1,no_trajectory_change=len({b['end_hash'] for b in r['arms'].values()})==1,
            picked_better=d>0,picked_worse=d<0,offered_with_upside=a['offered'] and max(vs)>v)
    save(OUT/'selected-hard-series.json',series)
    conclusions=dict(**decision,held_direction_ceiling=counts,selected=series['totals'],
                     training=read(OUT/'training.json')['selected'])
    save(OUT/'iteration-results.json',conclusions)
    ledger.update(verified_recent_fixture_series=str((OUT/'selected-hard-series.json').relative_to(LEDGER)),
        latest_hard_iteration=str((OUT/'iteration-results.json').relative_to(LEDGER)),
        next_target='In matched contested arrivals, distinguish movement that changes the physical first touch from movement that leaves it unchanged. Check early control and the next opponent possession as well as the final score on new hard games.')
    save(LEDGER/'selection.json',ledger);print(series['fixtures'],series['totals'],counts,flush=True)


if __name__=='__main__':main()
