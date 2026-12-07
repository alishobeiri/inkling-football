"""Publish verified full-time results and the hard-game defensive replay evidence."""
from collections import Counter
from math import ceil
from pathlib import Path
import sys

from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from qualify_inkling import file_hash
from study_second_defender import BASE,OUT,LEDGER,files


def series():
    trials=[]
    for kind,label in [('factual','Cover or step'),('memory','Remember the run'),('narrow-lead','One-goal lead only'),('ranked','Replay-ranked runs')]:
        folder=OUT/(kind+'-full-matches')
        if not (folder/'decision.json').exists():
            continue
        trial=dict(kind=kind,label=label,decision=read(folder/'decision.json'),groups={})
        stages=[(folder,'screen','screen'),(folder,'repeat','repeat')]
        if kind=='narrow-lead':
            independent=OUT/'narrow-lead-independent'
            stages.extend([(independent,'first','fresh check'),(independent,'confirmation','fresh repeat')])
        for root,stage,group in stages:
            if not (root/(stage+'.json')).exists():
                continue
            r=read(root/(stage+'.json'))
            assert len({v['seed'] for v in r['pairs']})==40
            for col,key in [('current','current'),('support','support')]:
                assert score_totals([v[key] for v in r['pairs']])==r['totals'][col]
            dirs=list(root.glob(stage+'-*/support'))
            assert len(dirs)==2 and all(len(read(d/'verified-decisions.json'))==20 for d in dirs)
            trial['groups'][group]={k:r[k] for k in ('totals','offers','changed','changed_matches','moves','passed','paired_intervals')}
        trials.append(trial)
    root=OUT/'after-winning-the-tackle/action-values/secure-ground-outlets/fresh-full-matches'
    if (root/'decision.json').is_file() and read(root/'decision.json').get('played'):
        row=dict(kind='secure-ground',label='Pass after a regain',decision=read(root/'decision.json'),groups={})
        for stage in ('screen','confirmation'):
            if not (root/(stage+'.json')).exists():continue
            result=read(root/(stage+'.json'))
            directories=[d for d in root.glob(stage+'-*/*') if d.is_dir() and d.name in ('current','outlet')]
            assert len(directories)==4 and all(len(read(d/'verified-decisions.json'))==20 for d in directories)
            assert len({p['seed'] for p in result['pairs']})==40
            for k in ('current','outlet'):
                assert score_totals([v[k] for v in result['pairs']])==result['totals'][k]
            row['groups']['screen' if stage=='screen' else 'repeat']=dict(
                totals=dict(current=result['totals']['current'],support=result['totals']['outlet']),
                passing=result['passing'],offers=result['offered'],changed=result['changed'],passed=result['passed'],
                paired_intervals=result['intervals'])
        trials.append(row)
    return trials


def plot(trials):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    groups=[(trial['label'] if group=='screen' else trial['label'].replace(' only','')+(', repeat' if group in ('repeat','fresh repeat') else ', fresh'), r)
            for trial in trials for group,r in trial['groups'].items()]
    fig,axes=plt.subplots(1,4,figsize=(11.8,2.5+.68*len(groups)),sharey=True)
    fig.subplots_adjust(left=.16,right=.97,bottom=.17,top=.76,wspace=.34)
    colors=['#355a7b','#bb641b']
    for ax,field,title in zip(axes,('wins','clean_wins','goals_for','goals_against'),('Won the match','Won without conceding','Goals scored','Goals conceded')):
        rates=field in ('wins','clean_wins')
        vals=[]
        for j,(label,r) in enumerate(groups):
            a,b=(r['totals'][k][field] for k in ('current','support'))
            vals.extend([a,b]);y=len(groups)-1-j
            ax.plot([a,b],[y,y],color='#bac0c3',lw=3,zorder=1)
            for k,v in enumerate([a,b]):
                ax.scatter(v,y,marker=('o','D')[k],s=55,color=colors[k],zorder=3)
                ax.annotate(f'{v/40:.1%}'.replace('.0%','%') if rates else str(v),(v,y),
                            xytext=(0,7 if k==0 else -13),textcoords='offset points',ha='center',color=colors[k],fontsize=9)
        lo=max(0,min(vals)-4);hi=max(vals)+4
        # Keep both percentage panels on the same denominator and axis scale.
        if rates:
            lo,hi=0,40
            ax.set_xticks([0,10,20,30,40],['0','25','50','75','100%'])
        ax.set_xlim(lo,hi);ax.set_ylim(-.62,len(groups)-.38)
        ax.set_yticks(range(len(groups)),[g[0] for g in groups][::-1],fontsize=9)
        ax.tick_params(axis='both',length=0,pad=6,labelcolor='#35424a',labelsize=9)
        ax.grid(axis='x',color='#e2e6e7',linewidth=.7)
        ax.set_title(title,fontsize=11.5,loc='left',weight='semibold',pad=9)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.045,.93,'Defensive prompts against hard opponents',weight='bold',fontsize=17,color='#263641')
    fig.text(.045,.855,'Each row compares both players on the same 40 full matches.',fontsize=10,color='#485762')
    handles=[Line2D([],[],linestyle='',marker=m,color=c,label=l)
             for m,c,l in zip(('o','D'),colors,('Current player at start of trial','Defensive prompt'))]
    fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.55,.02),fontsize=10)
    fig.savefig(OUT/'hard-defensive-trials.png',dpi=170,facecolor='white')
    plt.close(fig)


def remember():
    folder=OUT/'memory-full-matches'
    result={}
    for group in ('screen','repeat'):
        if not (folder/(group+'.json')).exists():continue
        totals=Counter()
        for path in folder.glob(group+'-*/support/match-*.json'):
            game=load_match(path)
            for i,r in enumerate(game['decisions']):
                tag=r.get('second_defender')
                if not tag:continue
                if 'intent' not in tag:
                    totals['openings']+=1
                else:
                    totals['followups']+=1
                    before=game['decisions'][i-1]
                    assert before['second_defender'] and r['state']['active']==before['state']['active']==tag['actor']
                    assert set(tag['options'])=={tag['original'],tag[tag['intent']]} and 1<=tag['age']<=3
                    totals['continued']+=r['reply']==tag[tag['intent']]
                    totals['changed_course']+=r['reply']==tag['original']
                    totals['kept_'+tag['intent']]+=r['reply']==tag[tag['intent']]
        result[group]=totals
    return result


def read_all(folder,names):
    return {n:read(folder/(n+'.json')) for n in names}


def profile_series(selected):
    prior=BASE/'full-hard-matches/player'
    outlet=OUT/'after-winning-the-tackle/action-values/secure-ground-outlets/fresh-full-matches'
    folders={}
    if selected.resolve()==prior.resolve():
        for stage,ps in files().items():
            folders['original_'+stage]=ps
        arm='current'
    elif selected.resolve()==(OUT/'narrow-lead-full-matches/player').resolve():
        folders['screen']=list((OUT/'narrow-lead-full-matches').glob('screen-*/support/match-*.json'))
        arm='support'
    elif selected.resolve()==(outlet/'player').resolve():
        arm=None
    else:
        raise ValueError('A different selected player needs its own verified fixture series.')
    for stage in ('first','confirmation'):
        independent=OUT/'narrow-lead-independent'
        if arm is not None and (independent/(stage+'.json')).exists():
            folders[stage]=list(independent.glob(stage+'-*/'+arm+'/match-*.json'))
    if selected.resolve() in (prior.resolve(),(outlet/'player').resolve()):
        outlet_arm='current' if selected.resolve()==prior.resolve() else 'outlet'
        for stage in ('screen','confirmation'):
            if (outlet/(stage+'.json')).exists():
                folders['fresh_outlet_'+stage]=list(outlet.glob(stage+'-*/'+outlet_arm+'/match-*.json'))
    scores={}
    seen=set()
    sha=file_hash(selected/'features.json')
    for stage,ps in folders.items():
        assert len(ps)==40
        elig={folder:{v['seed']:v['score'] for v in read(folder/'verified-decisions.json') if v['verified_decisions']==3001}
              for folder in {p.parent for p in ps}}
        for folder in elig:
            assert file_hash(folder/'features.json')==sha
        stage_scores=[]
        for p in sorted(ps,key=lambda p:int(p.stem[6:])):
            seed=int(p.stem[6:])
            assert seed not in seen and seed in elig[p.parent]
            stage_scores.append(dict(seed=seed,score=elig[p.parent][seed]))
            seen.add(seed)
        scores[stage]=stage_scores
    result=dict(fixtures=len(seen),feature_sha256=sha,totals=score_totals([r['score'] for rs in scores.values() for r in rs]),cohorts=scores)
    save(OUT/'selected-hard-series.json',result)
    return {k:v for k,v in result.items() if k!='cohorts'}


def publish():
    trials=series()
    assert {'factual','memory'} <= {t['kind'] for t in trials}
    vals=('train','validation','confirmation')
    paths={'roles':'matched-roles','mechanical_switch':'switch-after-deflection',
           'reactive_switch':'react-after-switch','ranked_roles':'learned-role-values',
           'bootstrapped_roles':'five-second-value','switch_recipient':'predict-selected-shirt'}
    ledger=read(LEDGER/'selection.json')
    selected=LEDGER/ledger['player']
    assert file_hash(selected/'features.json')==ledger['feature_sha256']
    report=dict(selected=ledger['player'],selected_profile_sha256=ledger['feature_sha256'],trials=trials,
                current_before_study=read(BASE/'iteration-results.json')['full_time']['forecast'],
                clean_sheet_progression=remember(),coverage=read(OUT/'coverage-before-concessions.json')['stats'],
                observations=read(OUT/'observations.json')['summary'],video='cover-or-step.mp4',chart='hard-defensive-trials.png')
    for name,folder in paths.items():
        stages=vals if name not in ('reactive_switch','ranked_roles') else vals[1:]
        report[name]=read_all(OUT/folder,stages)
    report['critic_calibration']=read(OUT/'five-second-value/calibration.json')
    report['forecast_gated_switch']=read_all(OUT/'predict-selected-shirt',('validation-reactive','confirmation-reactive'))
    report['switch_movement']={stage:read(OUT/'react-after-switch'/(stage+'-movement.json'))['summary'] for stage in vals[1:]}
    report['runs_after_one_tick']={t['kind']:read(OUT/(t['kind']+'-full-matches')/'continued-runs.json')['counts']
                                   for t in trials if (OUT/(t['kind']+'-full-matches')/'continued-runs.json').exists()}
    report['regain_loss_origins']=read(OUT/'losses-before-concessions.json')['summary']
    report['regain_button_screen']=read_all(OUT/'after-winning-the-tackle', vals)
    report['regain_button_rank']=read_all(OUT/'after-winning-the-tackle/action-values', vals)
    report['independent_lead_test']=read(OUT/'narrow-lead-independent/decision.json')
    report['after_first_lead']={stage:v['totals'] for stage,v in read(OUT/'after-first-lead.json').items()}
    action_values=OUT/'after-winning-the-tackle/action-values'
    report['regain_pass_contacts']={k:read(action_values/'physical-kicks'/(name+'.json'))['totals']
                                   for k,name in [('train','report'),('validation','validation')]}
    report['regain_rank_reactive']=read(action_values/'hosted-counterfactuals/decision.json')
    report['safe_ground_outlets']=read_all(action_values/'secure-ground-outlets',vals)
    report['safe_ground_outlet_hosted']=read(action_values/'secure-ground-outlets/fresh-hosted/decision.json')
    prompt_check=read(action_values/'secure-ground-outlets/fresh-hosted/prompt-check/results.json')
    report['outlet_prompt_check']={k:prompt_check[k] for k in ('n','totals','order_changed_action')}
    reverse=read(action_values/'secure-ground-outlets/fresh-hosted/prompt-check/endorsed-order.json')
    report['outlet_prompt_check']['reversed_with_recommendation']={k:reverse[k] for k in ('n','totals','changed')}
    report['four_ticks_earlier']=read_all(OUT/'after-winning-the-tackle/four-ticks-earlier',('train','validation'))
    first_touch=OUT/'after-winning-the-tackle/first-touch-pass-or-carry'
    if (first_touch/'decision.json').exists():
        from confirm_secure_regain_pass import summary
        first_result=read(first_touch/'decision.json')
        records=[r for f in sorted(first_touch.glob('group-*/seed-*.json')) for r in read(f)['records']]
        assert len(list(first_touch.glob('group-*/seed-*.json')))==40
        assert first_result['pooled']==summary(records)
        partition={'kept':[], 'changed_to_pass':[], 'changed_to_run':[]}
        for row in records:
            button=row['chosen']
            assert button in row['tag']['options']
            if button==row['tag']['original']:
                partition['kept'].append(row)
            elif button==row['tag']['ground']:
                partition['changed_to_pass'].append(row)
            else:
                assert button==row['tag']['run']
                partition['changed_to_run'].append(row)
        first_result['by_choice']={key:summary(rows) for key,rows in partition.items()}
        first_result['additional_concessions']=read(first_touch/'extra-goals.json')['cases']
        first_result['replay']='first-touch-counterattack.mp4'
        assert (OUT/first_result['replay']).is_file()
        report['first_touch_lane_context']=first_result
    report['safe_outlets_full_time']=read(action_values/'secure-ground-outlets/fresh-full-matches/decision.json')
    first_pass=read(action_values/'secure-ground-outlets/fresh-full-matches/first-changed-pass.json')
    report['first_changed_outlet']={stage:{k:v for k,v in group.items() if k!='cases'} for stage,group in first_pass.items()}
    report['lead_conversion']=read(OUT/'lead-conversion.json')
    lead_timing=read(OUT/'when-to-protect-first-lead/decision.json')
    report['lead_timing_rule']={k:v for k,v in lead_timing.items() if k not in ('candidates','training','replication')}
    for group in ('training','replication'):
        if group in lead_timing:
            report['lead_timing_rule'][group]={k:v for k,v in lead_timing[group].items() if k!='selections'}
    report['full_match_clip']='protecting-a-one-goal-lead.mp4'
    report['confirmed_outlet_clip']='passing-out-of-pressure.mp4'
    report['selected_hard_series']=profile_series(selected)
    assert all((OUT/report[k]).is_file() for k in ('chart','video','full_match_clip','confirmed_outlet_clip'))
    save(OUT/'iteration-results.json',report)
    ledger['latest_hard_iteration']=str((OUT/'iteration-results.json').relative_to(LEDGER))
    ledger['verified_recent_fixture_series']=str((OUT/'selected-hard-series.json').relative_to(LEDGER))
    ledger['next_target']=('Price the counterattack after a failed first touch, alongside the attack given up by passing. '
        'The ground-outlet prompt had 85 fewer own-half losses but ten fewer goals scored in forty new full matches. '
        'The first-touch pass-or-carry prompt had four fewer own-half losses across 119 reacting forks, yet allowed '
        'three additional goals. Two followed long-pass choices. Compare where an opponent can intercept and how '
        'quickly cover can reach the route to goal, then evaluate the value of passing against keeping the forward run. '
        'Measure goals scored, goals conceded and clean wins from kickoff against the hard opponent.')
    save(LEDGER/'selection.json',ledger)
    print('Saved',len(trials),'verified full-match comparisons for',ledger['player'],flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['plot']:
        plot(series())
    else:
        publish()
