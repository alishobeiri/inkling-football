"""Publish paired terminal estimates, uncertainty, qualified players, and a unique-fixture ledger."""
from collections import Counter,defaultdict

from finish_regain_pass_or_carry import OUT,PRIOR
from match_analysis import score_totals
from match_store import load_match,save
from play_counterattack_assignment import CURRENT
from play_crowded_warning import read
from play_regain_return_matches import LIVE
from qualify_inkling import file_hash
from report_counterattack_cost import verified_fixtures
from report_hard_outlet_iteration import differences
from score_regain_match_policy import POLICY,TRAIN,HELD,data
from study_second_defender import LEDGER


def metrics(rows):
    wanted=Counter();pairs=[];times=Counter();actions=defaultdict(Counter);coverage=Counter()
    for r in rows:
        tag=r['tag']
        coverage['current_conceded']+=r['score'][1]>0
        if tag is None:
            a=b=r['score']
            coverage['conceded_without_offer']+=r['score'][1]>0
        else:
            a,b=[r['scores'][tag[k]] for k in ('carry','passing')]
            coverage['already_conceded_at_offer']+=tag['score'][1]>0
            coverage['current_conceded_after_still_clean_offer']+=tag['score'][1]==0 and r['score'][1]>0
            coverage['either_arm_kept_sheet_when_still_clean']+=tag['score'][1]==0 and min(a[1],b[1])==0
            coverage['both_arms_conceded_from_still_clean']+=tag['score'][1]==0 and min(a[1],b[1])>0
            factor=1 if tag['original']==tag['carry'] else -1
            short=r['short']['150'];soon=factor*((short[1][0]-short[1][1])-(short[0][0]-short[0][1]))
            full=(b[0]-b[1])-(a[0]-a[1])
            times['same_15s_score_different_terminal_margin']+=soon==0 and full!=0 and short[0]==short[1]
            times['different_terminal_margin']+=full!=0
            times['different_15s_margin']+=soon!=0
            times['both_margins_differ']+=bool(soon and full)
            times['both_margins_differ_same_direction']+=bool(soon*full>0)
            times['15s_total_margin_pass_minus_carry']+=soon
            times['terminal_total_margin_pass_minus_carry']+=full
            c=actions[tag['passing']]
            c.update(n=1,gf=b[0]-a[0],ga=b[1]-a[1],better_terminal_margin=full>0,worse_terminal_margin=full<0)
        wanted['could_win']+=any(x>y for x,y in (a,b))
        wanted['could_win_cleanly']+=any(x>y and y==0 for x,y in (a,b))
        wanted['either_can_avoid_concession']+=any(y==0 for x,y in (a,b))
        pairs.append(dict(current=a,early_pass=b))
    return dict(fixtures=len(rows),eligible=sum(bool(r['tag']) for r in rows),
                carry=score_totals([r['current'] for r in pairs]),passing=score_totals([r['early_pass'] for r in pairs]),
                paired_intervals=differences(pairs),terminal_oracle_ceilings=wanted,horizons=times,by_pass=actions,
                first_concession_timing=coverage)


def possession_calibration():
    """Score each pre-match forecast against the independent native replay of its button."""
    root=OUT/'five-second-outlook'
    rates=read(root/'model.json')['rates']
    examples=defaultdict(list)
    for group in HELD:
        picks=read(root/(group+'-choices.json'))
        for pick in picks:
            observed=read(OUT/'native-outlets'/group/f"match-{pick['seed']}.json")
            if not observed:
                assert not pick['probabilities']
                continue
            for name,arm in observed[0]['arms'].items():
                actual=dict(own_half_loss=bool(arm['loss'] and arm['loss'][2]),
                            outlet=arm['teammate_before_loss'] is not None,advanced=arm['advanced'])
                forecast=pick['probabilities'][arm['requested']]
                for event,y in actual.items():
                    examples[name,event].append((forecast[event],int(y)))
    results={}
    for (name,event),rows in examples.items():
        def average(values):return sum(values)/len(rows)
        results.setdefault(name,{})[event]=dict(n=len(rows),observed=average(y for _,y in rows),
            mean_forecast=average(q for q,_ in rows),brier=average((q-y)**2 for q,y in rows),
            constant_training_rate_brier=average((rates[event]-y)**2 for _,y in rows))
    return results


def first_touch_possession(root,stage):
    paired=read(root/(stage+'.json'))
    results={k:Counter() for k in ('current','challenger')}
    for pair in paired['pairs']:
        t=pair['first']
        if t is None:continue
        for arm,counts in results.items():
            path,=root.glob(f"{stage}-*/{arm}/match-{pair['seed']}.json")
            game=load_match(path);rows=game['decisions']+[dict(state=game['final_state'])]
            start=rows[t]['state'];shirt=start['active'];received=False
            counts['changed_fixtures']+=1
            for row in rows[t+1:t+51]:
                s=row['state']
                if s['score']!=start['score'] or s['mode']!='normal':break
                owner,n=s['possession']
                if owner==1:
                    counts['first_loss_in_own_half']+=s['ball'][0]<0
                    break
                received|=owner==0 and n!=shirt
            counts['teammate_controlled_before_loss']+=received
    return results


def before_control():
    from lead_reception import read as contact
    folder=OUT/'when-a-turn-can-still-keep-the-ball'
    results=read(folder/'report.json')
    paths={int(p.stem[6:]):p for trial in ('recurring','while-level-or-behind')
           for p in (LIVE/trial).glob('screen-*/current/match-*.json')}
    counts=Counter()
    for f in folder.glob('match-*.json'):
        case=read(f);tested=case.get('branches',{}).get('loss',{}).get('-2')
        if not tested:continue
        t=case['receipt'];rows=load_match(paths[case['seed']])['decisions']
        s=rows[t-2]['state'];same=s['active']==rows[t]['state']['possession'][1]
        offered=bool(contact(s,include_scoreless=True));rescued=any(tested['turns'].values())
        counts.update(states=1,same_controlled_player=same,existing_geometry_detected=offered,
                      physically_rescuable=rescued,rescuable_and_detected=rescued and offered)
    results['two_ticks_before_receipt']=counts
    return results


def selected_series(active,roots):
    digest=file_hash(active/'features.json')
    cohorts={}
    if active.resolve()==CURRENT.resolve():
        prev=read(PRIOR/'selected-hard-series.json')
        assert prev['feature_sha256']==digest
        cohorts.update(prev['cohorts'])
    for root in roots:
        for stage in read(root/'decision.json')['stages']:
            paired=read(root/(stage+'.json'))
            if active.resolve()==CURRENT.resolve():
                arm='current'
                source=next(d for d in (root,LIVE/'recurring') if (d/f'{stage}-1/current/verified-decisions.json').is_file())
            elif active.resolve()==(root/'player').resolve():
                arm='challenger';source=root
            else:continue
            expected={p['seed']:p[arm] for p in paired['pairs']}
            games=verified_fixtures(source,stage,arm,digest,expected)
            family={'while-level-or-behind':'score_aware_','first-touch-turn':'first_touch_turn_',
                    'uncertain-outlet':'uncertain_outlet_'}.get(root.name,'regain_pass_or_carry_')
            k=family+stage
            if k in cohorts:assert cohorts[k]==games
            cohorts[k]=games
    all_games=[r for group in cohorts.values() for r in group]
    assert all_games and len({r['seed'] for r in all_games})==len(all_games)
    return dict(fixtures=len(all_games),feature_sha256=digest,totals=score_totals([r['score'] for r in all_games]),cohorts=cohorts)


def main():
    roots=[LIVE/name for name in ('recurring','one-off','while-level-or-behind','outlook','first-touch-turn','uncertain-outlet') if (LIVE/name/'decision.json').exists()]
    assert {r.name for r in roots}>={'recurring','one-off','while-level-or-behind','first-touch-turn','uncertain-outlet'}
    decisions={r.name:read(r/'decision.json') for r in roots}
    ledger=read(LEDGER/'selection.json')
    active=LEDGER/ledger['player']
    win=[r for r in roots if decisions[r.name]['qualified']]
    if win:
        def key(r):
            pairs=[p for stage in ('screen','confirmation') for p in read(r/(stage+'.json'))['pairs']]
            a,b=[score_totals([p[k] for p in pairs]) for k in ('current','challenger')]
            return (b['clean_wins']-a['clean_wins'],b['wins']-a['wins'],a['goals_against']-b['goals_against'],
                    b['goals_for']-a['goals_for']-b['goals_against']+a['goals_against'])
        best=max(win,key=key);dest=best/'player'
        if active.resolve() in (CURRENT.resolve(),dest.resolve()):
            active=dest
            ledger.update(player=str(active.relative_to(LEDGER)),prior_player=str(CURRENT.relative_to(LEDGER)),
                selected=decisions[best.name]['candidate'],
                feature_sha256=file_hash(active/'features.json'),paired_report=str((best/'decision.json').relative_to(LEDGER)),
                reason='Preserved wins, clean wins and goal difference, and improved clean wins or goals conceded across two distinct forties of new hard fixtures.')
    series=selected_series(active,roots)
    save(OUT/'selected-hard-series.json',series)
    fitrows=[r for g in TRAIN for r in data(g)];heldrows=[r for g in HELD for r in data(g)]
    reports={}
    for d in roots:
        decision=decisions[d.name]
        reports[d.name]=dict(**decision,full_matches={k:{n:v for n,v in read(d/(k+'.json')).items() if n!='pairs'} for k in decision['stages']})
        combined=[r for group in decision['stages'] for r in read(d/(group+'.json'))['pairs']]
        assert len({r['seed'] for r in combined})==len(combined)
        reports[d.name]['pooled']=dict(fixtures=len(combined),
            totals={k:score_totals([r[k] for r in combined]) for k in ('current','challenger')},
            intervals=differences([dict(current=r['current'],early_pass=r['challenger']) for r in combined]))
        for stage in decision['stages']:
            shapes={}
            for arm in ('current','challenger'):
                base=d if arm=='challenger' or (d/f'{stage}-1/current/summary.json').is_file() else LIVE/'recurring'
                total=Counter()
                for i in (1,2):total.update(read(base/f'{stage}-{i}'/arm/'summary.json')['passing'])
                shapes[arm]=dict(total)
            reports[d.name]['full_matches'][stage]['open_play_passing']=shapes
            if d.name=='first-touch-turn':
                reports[d.name]['full_matches'][stage]['five_seconds_after_first_turn']=first_touch_possession(d,stage)
    report=dict(selected_player=str(active.relative_to(LEDGER)),selected_fixtures=series['fixtures'],selected_totals=series['totals'],
                paired_training=metrics(fitrows),paired_holdout=metrics(heldrows),
                verified_alternative_decisions=sum(r.get('verified',0) for r in fitrows+heldrows),
                full_match_trials=reports,forecast_prompt=read(POLICY/'decision.json'),
                terminal_reward_adapter=read(OUT/'full-time-reward-adapter/decision.json'),
                adapter_training=read(OUT/'full-time-reward-adapter/learning.json'),
                five_second_outlook=read(OUT/'five-second-outlook/decision.json'),
                five_second_forecast_calibration=possession_calibration(),
                first_concession_audit=read(OUT/'first-concessions-in-new-fixtures.json'),
                first_touch_turn_coverage=read(OUT/'first-touch-turn-coverage.json')['summary'],
                turn_timing_probe=before_control(),
                uncertain_outlet_archive=read(LIVE/'uncertain-outlet/archived-check.json'),
                native_outlets=read(OUT/'native-outlets/report.json'),
                agreement=read(OUT/'agreement-between-prompts/decision.json'),
                branch_lookup_verification=read(OUT/'from-kickoff-lookup-check/verified-lookup.json'),
                repeated_futures=read(OUT/'repeat-the-same-position/report.json'))
    save(OUT/'iteration-results.json',report)
    ledger.update(latest_hard_iteration=str((OUT/'iteration-results.json').relative_to(LEDGER)),
                  verified_recent_fixture_series=str((OUT/'selected-hard-series.json').relative_to(LEDGER)),
                  next_target='Learn a movement choice just before a contested own-half touch. In the native timing probe seven of nineteen imminent losses could be avoided by changing direction two ticks before control, compared with two on the touch. Include retained possessions when learning so an unnecessary change carries a cost. Test from new hard kickoffs.')
    save(LEDGER/'selection.json',ledger)
    print('Selected',series['fixtures'],series['totals'])
    print('Held paired outcomes',report['paired_holdout'])
    print('Verified alternative decisions',report['verified_alternative_decisions'])


if __name__=='__main__':
    main()
