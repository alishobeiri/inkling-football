"""Test the frozen cross forecast and defensive read on paired complete hard matches."""
from random import Random
import shutil

from bootstrap_support_role import wait
from check_archived_hard_player import OUT as REFERENCE
from compare_clean_defenses import frozen_json
from match_analysis import score_totals
from match_store import load_match,save
from play_counterattack_assignment import stage
from play_crowded_warning import read
from qualify_inkling import ROOT,file_hash
from report_counterattack_cost import verified_fixtures
from study_second_defender import LEDGER
from trace_wide_deliveries import OUT
from wide_delivery import SYSTEM


def prepare_fixtures():
    name=OUT/'paired-fixtures.json'
    if not name.exists():
        used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
        rng=Random('defend the first touch on a cross on hard')
        seeds=[]
        while len(seeds)<80:
            s=rng.randrange(30000000,1900000000)
            if s not in used and s%2==len(seeds)%2:
                seeds.append(s);used.add(s)
        frozen_json(name,dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],
            confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])],
            method='Use previously unplayed full hard fixtures. Show the likely receiver and goal-side cover when an inward delivery from wide is predicted to reach an opponent with at least 55% confidence. The player may keep its ordinary action. Re-read after a controlled shirt change or three ticks; the game selects the shirt on switch. Check time to regain, opponent control, goals for and against, wins and clean wins. Require the full paired selection standard on both groups of forty.'))
    return read(name)


def possession_after(g,t):
    rows=g['decisions'];base=rows[t]['state']['score'];streak=0;recovery=None;opponent_first=None;ga=gf=False
    for j in range(t+1,min(t+81,len(rows))):
        s=rows[j]['state']
        if s['score']!=base:
            gf=s['score'][0]>base[0];ga=s['score'][1]>base[1]
            break
        if s['mode']!='normal':break
        side=s['possession'][0]
        if side!=-1 and opponent_first is None:opponent_first=side==1
        streak=streak+1 if side==0 else 0
        if streak==3:
            recovery=j-t
            break
    return dict(recovery=recovery,opponent_first=opponent_first,gf=gf,ga=ga)


def effects(group,result):
    situations=[]
    for p in result['pairs']:
        if p['first'] is None:continue
        s=p['seed'];t=p['first']
        data={}
        for arm in ('current','challenger'):
            files=list((OUT/'fresh').glob(f'{group}-*/{arm}/match-{s}.json'))
            assert len(files)==1
            g=load_match(files[0])
            if arm=='challenger':
                tag=g['decisions'][t]['defend_wide_delivery']
                info=g['decisions'][tag['start']]['cross_forecast']
            data[arm]=possession_after(g,t)
        situations.append(dict(seed=s,tick=t,receiver=tag['receiver'],corner=info['corner'],**data))
    return situations


def main():
    fixtures=prepare_fixtures()
    wait(OUT/'forecast-performance.json')
    wait(REFERENCE/'decision.json')
    ledger=read(LEDGER/'selection.json')
    earlier=read(REFERENCE/'selected-hard-series.json')
    reference=LEDGER/ledger['player'];assert earlier['feature_sha256']==file_hash(reference/'features.json')
    profile=OUT/'player';profile.mkdir(exist_ok=True)
    feature=read(reference/'features.json');cfg=read(OUT/'forecast.json')
    feature['defend_wide_delivery']=dict(system=SYSTEM,**cfg)
    frozen_json(profile/'features.json',feature)
    for name in ('tactics.txt','sampler-checkpoint.txt'):
        if not (profile/name).exists():shutil.copyfile(reference/name,profile/name)
        assert file_hash(reference/name)==file_hash(profile/name)
    frozen_json(OUT/'starting-player.json',dict(reference=str(reference.relative_to(LEDGER)),sha256=earlier['feature_sha256']))
    groups={};comparisons={}
    for group in ('screen','confirmation'):
        r=stage(group,fixtures[group],root=OUT/'fresh',participant=profile,incumbent=reference,tag_name='defend_wide_delivery')
        groups[group]=r;comparisons[group]=effects(group,r)
        save(OUT/'matched-delivery-outcomes.json',comparisons)
        if not r['passed']:break
    qualified=len(groups)==2 and r['passed']
    active=profile if qualified else reference
    arm='challenger' if qualified else 'current'
    digest=file_hash(active/'features.json')
    cohorts={} if qualified else earlier['cohorts'].copy()
    for group,r in groups.items():
        expected={p['seed']:p[arm] for p in r['pairs']}
        cohorts['wide_delivery_'+group]=verified_fixtures(OUT/'fresh',group,arm,digest,expected)
    games=[r for paths in cohorts.values() for r in paths]
    assert len(games)==len({p['seed'] for p in games})
    series=dict(feature_sha256=digest,fixtures=len(games),totals=score_totals([p['score'] for p in games]),cohorts=cohorts)
    save(OUT/'selected-hard-series.json',series)
    ledger=read(LEDGER/'selection.json');assert (LEDGER/ledger['player']).resolve()==reference.resolve()
    if qualified:
        ledger.update(selected='Read their cross and protect the shooting lane',player=str(profile.relative_to(LEDGER)),
            prior_player=str(reference.relative_to(LEDGER)),paired_report=str((OUT/'decision.json').relative_to(LEDGER)),
            feature_sha256=digest,reason='Qualified on two independent full hard-match blocks with the frozen cross forecast.')
    ledger.update(verified_recent_fixture_series=str((OUT/'selected-hard-series.json').relative_to(LEDGER)),
        latest_hard_iteration=str((OUT/'decision.json').relative_to(LEDGER)),
        next_target='Use the actual first changed cross, possession outcome and full-match result to choose the next revision.')
    save(LEDGER/'selection.json',ledger)
    report=dict(qualified=qualified,stages={k:v['totals'] for k,v in groups.items()},selected=series['totals'])
    save(OUT/'decision.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
