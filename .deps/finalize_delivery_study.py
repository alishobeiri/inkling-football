"""Publish paired hard-game results without counting reused opponents twice."""
from collections import Counter
from pathlib import Path
import json
from match_store import save

STUDY=Path('runs/hard-development/defensive-reinforcement-01/pass-delivery-before-release').resolve()
LEDGER=STUDY.parent

def read(p):return json.loads(p.read_text())


def plot(shared,recipient):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.8),gridspec_kw={'width_ratios':[1,1.12,.90]});fig.subplots_adjust(left=.065,right=.98,top=.70,bottom=.23,wspace=.28)
    fig.text(.065,.92,'Playing out from the back on Hard',fontsize=20,weight='bold',color='#19352f')
    fig.text(.065,.83,'Same 40 newly drawn 11v11 fixtures for all three contexts. Every match ran to the final whistle.',fontsize=10.5,color='#405951')
    styles=[('current','Original','#65798b'),('geometry','Pass risk','#147863'),('ranked','Ranked receivers','#d58234')];totals=shared['totals']
    for ax,title,keys,labels in [(axes[0],'Match results',('wins','clean_wins'),('Wins','Clean wins')),(axes[1],'Goals per match',('goals_for','goals_against'),('Scored','Conceded'))]:
        top=0
        for j,(s,name,color) in enumerate(styles):
            vals=[totals[s][k]/(40 if k.startswith('goals_') else 1) for k in keys];top=max(top,max(vals));bars=ax.bar([i+(j-1)*.27 for i in range(len(keys))],vals,.245,color=color,label=name)
            ax.bar_label(bars,labels=[f'{v:.2f}' if keys[0]=='goals_for' else f'{v:.0f}' for v in vals],fontsize=8,padding=3)
        ax.set_title(title,loc='left',fontsize=13,weight='bold',pad=13);ax.set_xticks(range(len(keys)),labels);ax.set_ylim(0,40 if keys[0]=='wins' else top*1.20)
    ax=axes[2];names=['Geometry','Learned'];rs=[recipient['teammate'][k] for k in ('screen','confirm')];n=sum(r['n'] for r in rs);vs=[sum(r[k] for r in rs)/n*100 for k in ('old','learned')]
    bars=ax.bar([0,1],vs,.54,color=[styles[0][2],styles[2][2]]);ax.bar_label(bars,labels=[f'{v:.1f}%' for v in vs],fontsize=9,padding=3);ax.set_xticks([0,1],names);ax.set_ylim(0,80);ax.set_title('Correct receiver',loc='left',fontsize=13,weight='bold',pad=13)
    ax.text(.0,-.22,f'{n:,} held-out completed passes',transform=ax.transAxes,fontsize=8,color='#506760')
    for ax in axes:
        ax.grid(axis='y',color='#e3e9e7');ax.set_axisbelow(True);ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=9);ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.055,.03),ncols=3,frameon=False,fontsize=9)
    fig.savefig(STUDY/'hard-match-comparison.png',dpi=165,facecolor='white');plt.close(fig)


def plot_progress(stages):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter,MaxNLocator
    fig,axes=plt.subplots(2,2,figsize=(9.8,6.2));fig.subplots_adjust(left=.085,right=.975,bottom=.13,top=.80,wspace=.23,hspace=.59)
    fig.text(.085,.94,'Inkling against Hard, 40 matches at a time',fontsize=19,weight='bold',color='#19352f')
    fig.text(.085,.865,'Each point uses 40 distinct seeds. Both players faced the same opponent setup on every seed.',fontsize=10,color='#425a54')
    for ax,(k,title) in zip(axes.flat,[('wins','Win rate'),('clean_wins','Wins without conceding'),('goals_for','Goals scored per match'),('goals_against','Goals conceded per match')]):
        rates=k in ('wins','clean_wins')
        for a,name,col,marker in [('current','Original','#65798b','o'),('forecast','Pass-risk context','#167964','D')]:
            values=[q[a][k]/40 for q in stages]
            ax.plot(range(3),values,color=col,marker=marker,lw=2,ms=6,label=name)
            for j,v in enumerate(values):
                label=(f'{100*v:g}%' if rates else f'{v:.2f}')
                other=stages[j]['current' if a=='forecast' else 'forecast'][k]/40
                above=v>other or (v==other and a=='forecast')
                ax.annotate(label,(j,v),xytext=(0,9 if above else -14),textcoords='offset points',ha='center',fontsize=8,color=col)
        low=min(q[a][k]/40 for q in stages for a in ('current','forecast'));high=max(q[a][k]/40 for q in stages for a in ('current','forecast'))
        margin=max((high-low)*.62,.075 if rates else .15);ax.set_ylim(max(0,low-margin),min(1,high+margin) if rates else high+margin)
        if rates:ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(4));ax.set_xticks(range(3),['First 40','Fresh 40','Final 40']);ax.set_xlim(-.23,2.23)
        ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=8);ax.grid(axis='y',color='#e2e9e6');ax.set_axisbelow(True);ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=8)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.072,.007),ncols=2,frameon=False,fontsize=9)
    fig.savefig(STUDY/'hard-progress.png',dpi=165,facecolor='white');plt.close(fig)


def main():
    orig=STUDY/'full-hard-matches';rank=STUDY/'receiver-at-contact';shared=read(STUDY/'shared-confirmation/results.json');receiver=read(rank/'results.json');report=read(STUDY/'iteration-results.json');terminal=read(STUDY/'one-pass-to-full-time/learned-final-goal-difference/results.json')
    original_series=read(LEDGER/'examples-of-defensive-recovery/original-player-series.json');groups=list(original_series['groups']);base_seeds={n for g in groups for n in g['seeds']}
    validation=read(STUDY/'independent-validation/results.json');verified=read(orig/'fresh.json')['pairs']+validation['pairs'];assert len(verified)==80;totals=Counter(original_series['totals'])
    batches=read(orig/'design.json')['groups']['fresh']+read(STUDY/'independent-validation/design.json')['seeds']
    for j,seeds in enumerate(batches,1):
        assert not base_seeds.intersection(seeds);base_seeds.update(seeds);rows=[r['current'] for r in verified if r['seed'] in seeds];assert len(rows)==20
        t=dict(wins=sum(a>b for a,b in rows),draws=sum(a==b for a,b in rows),losses=sum(a<b for a,b in rows),goals_for=sum(a for a,b in rows),goals_against=sum(b for a,b in rows),clean_wins=sum(a>b==0 for a,b in rows),clean_sheets=sum(b==0 for _,b in rows));totals.update(t);groups.append(dict(group=len(groups)+1,seeds=seeds,source=f'pass-delivery confirmation {j}',**t))
    assert len(base_seeds)==original_series['games']+80;save(STUDY/'original-player-series.json',dict(original_series,groups=groups,games=len(base_seeds),totals=totals))
    ledger=read(LEDGER/'selection.json');selected=ledger['player'];rankscreen=read(rank/'full-hard-matches/screen.json');primary=read(orig/'decision.json');detail=read(STUDY/'earlier-control.json')['counts'];plot(shared,receiver)
    assert primary['promoted']
    if not validation['retained']:
        original=original_series['profile']
        ledger.update(player=original,feature_sha256=original_series['sha256'],selected='Early comparison of defensive movements, spaced at least thirty seconds',
            reason='The combined 120 hard fixtures did not preserve the original selection criteria. Retained the prior player.',
            paired_report=str((STUDY/'independent-validation/results.json').relative_to(LEDGER)))
        selected=original
    else:
        ledger.update(paired_report=str((STUDY/'independent-validation/results.json').relative_to(LEDGER)),reason='Improved clean wins or goals against while preserving wins and goal difference on the first two disjoint hard-match sets. Retained under the predeclared 120-game pooled rule after a separate forty-match audit.')
    sprint={s:{k:v for k,v in read(STUDY/'sprint-before-recovery'/(s+'.json')).items() if k!='records'} for s in ('first','repeat')}
    offers=changes=changed_games=0
    for path in (STUDY/'independent-validation').glob('third-*/forecast/match-*.json'):
        rows=read(path)['decisions'];tags=[r for r in rows if r.get('pass_delivery')]
        changed=sum(r['reply']!=r['pass_delivery']['original'] for r in tags)
        offers+=len(tags);changes+=changed;changed_games+=bool(changed)
    prefix=[r for stage in ('screen','fresh') for r in read(orig/(stage+'.json'))['pairs']]
    game_events={**read(orig/'turnovers.json'),**read(STUDY/'independent-validation/turnovers.json')}
    assert set(game_events)=={'screen','fresh','third'}
    passing={a:{name:sum((Counter(g[a][name]) for g in game_events.values()),Counter()) for name in ('passes','goals','possession')} for a in ('current','forecast')}
    report.update(groups=dict(primary['groups'],third=validation['third']),full_matches=120,full_time=validation['pooled'],
                  offers=sum(r['offers'] for r in prefix)+offers,changed_decisions=sum(r['changes'] for r in prefix)+changes,
                  changed_matches=sum(bool(r['changes']) for r in prefix)+changed_games,passing_and_turnovers=passing)
    plot_progress([primary['groups']['screen'],primary['groups']['fresh'],validation['third']])
    report.update(selected_player=selected,first_candidate_promoted=primary['promoted'],independent_validation={k:v for k,v in validation.items() if k!='pairs'},ranked_screen={k:rankscreen[k] for k in ('totals','offers','changes','changed_matches','passed')},
           shared_confirmation={k:v for k,v in shared.items() if k!='pairs'},terminal_action_value=terminal,
           isolated_full_time={s:read(STUDY/'one-pass-to-full-time'/(s+'.json')) for s in ('train','tune','confirm')},
           receiver_accuracy=receiver,earlier_control=detail,first_pass_after_regain=read(STUDY/'available-delivery-outcomes.json'),
           original_player_all_time=dict(games=len(base_seeds),totals=totals),
           sprint_on_approach=sprint,opponent_approaches=read(STUDY/'opponent-before-regain.json')['groups'],
           video='full-hard-matches/matched-passes.mp4',full_match=read(STUDY/'pass-risk-full-match-video.json'),
           ranked_receiver_match=read(STUDY/'full-match-video.json'),chart='hard-progress.png',receiver_chart='hard-match-comparison.png')
    save(STUDY/'iteration-results.json',report)
    ledger.update(latest_hard_iteration=str((STUDY/'iteration-results.json').relative_to(LEDGER)),historical_incumbent_series=str((STUDY/'original-player-series.json').relative_to(LEDGER)),
                  next_target='Examine the supporting defender just before the tackle. In 227 of the 318 brief controls where no eligible pass reached a teammate, an opponent had last owned the ball. Compare keeping the covering player goal-side with stepping that player into the loose ball when the first defender challenges. Verify who wins and retains the next touch, then compare full-time clean wins and goals conceded on the selected profile.')
    save(LEDGER/'selection.json',ledger);print('Saved',report['selected_player'],shared['totals'],flush=True)

if __name__=='__main__':main()
