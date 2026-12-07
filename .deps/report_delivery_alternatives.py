"""Roll up verified pass outcomes and complete fixtures, and plot their distinct denominators."""
from collections import Counter
from pathlib import Path
import json

from match_store import save

STUDY=Path('runs/hard-development/defensive-reinforcement-01/pass-delivery-before-release').resolve()


def read(p):return json.loads(p.read_text())


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    full=STUDY/'full-hard-matches';terminal=STUDY/'one-pass-to-full-time';desc=read(STUDY/'physical-results.json')
    held=[desc['groups'][s] for s in ('screen','confirm')]; positions=sum(g['positions'] for g in held)
    physical={a:sum((Counter(g['totals'][a]) for g in held),Counter()) for a in ('current','forecast')}
    try:
        games=read(full/'decision.json');paired=[r for k in games['groups'] for r in read(full/(k+'.json'))['pairs']]
    except FileNotFoundError:return
    count=len(paired);totals={a:sum((Counter(v[a]) for v in games['groups'].values()),Counter()) for a in physical}
    actual={a:Counter() for a in physical}
    for r in paired:
        if not (c:=r.get('first_choice')):continue
        for a,v in c['arms'].items():
            actual[a].update(windows=1,kick=v['kicked'],teammate=bool(v['next_touch'] and v['next_touch'][0]==0),
                             home_loss=v['loss'],advanced=v['advanced'],long_loose=v['long_loose'])
    isolated={s:read(terminal/(s+'.json')) for s in ('train','tune','confirm') if (terminal/(s+'.json')).is_file()}
    summary=dict(full_matches=count,full_time=totals,groups=games['groups'],promoted=games['promoted'],
                 held_positions=positions,held_alternatives=sum(g['changes'] for g in held),physical=physical,
                 isolated_full_time=isolated,first_changed_pass=actual,offers=sum(r['offers'] for r in paired),
                 changed_decisions=sum(r['changes'] for r in paired),changed_matches=sum(bool(r['changes']) for r in paired))
    save(STUDY/'iteration-results.json',summary)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.8,4.3),gridspec_kw={'width_ratios':[1.08,1]})
    fig.subplots_adjust(left=.074,right=.982,top=.70,bottom=.20,wspace=.25)
    fig.text(.074,.92,'Can Inkling play out of its own half more safely?',fontweight='bold',fontsize=18,color='#173434')
    fig.text(.074,.83,'Hard 11v11  ·  Original player and learned pass forecast',fontsize=11,color='#486262')
    colors=['#60788a','#15785b']; labels=['Original','Pass forecast']
    for axis,title,subtitle,keys,columns,den,fmt in [
            (ax,'Five seconds after the pass',f'{positions:,} held-out positions  ·  fixed follow-up buttons',
             ['Next teammate\ntouch','Own-half\ngiveaway','Advance\n8 metres'],['touch','loss','advanced'],positions,physical),
            (bx,'At the final whistle',f'{count} paired full games  ·  Inkling chooses each button',
             ['Wins','Clean wins','Goals\nconceded'],['wins','clean_wins','goals_against'],1,totals)]:
        axis.set_title(title,loc='left',weight='bold',fontsize=13,pad=16,color='#173434')
        axis.text(0,1.012,subtitle,transform=axis.transAxes,ha='left',fontsize=8.5,color='#526a68')
        maxval=0
        for j,a in enumerate(('current','forecast')):
            vals=[fmt[a][k]/den*(100 if den!=1 else 1) for k in columns];maxval=max(maxval,max(vals))
            bars=axis.bar([i+(j-.5)*.36 for i in range(3)],vals,width=.33,color=colors[j],label=labels[j]);axis.bar_label(bars,labels=[f'{v:.1f}%' if den!=1 else f'{v:g}' for v in vals],fontsize=8,padding=2)
        axis.set_ylim(0,maxval*1.21);axis.yaxis.set_major_locator(MaxNLocator(4,integer=True));axis.set_xticks(range(3),keys)
        axis.grid(axis='y',color='#e5ebea');axis.set_axisbelow(True);axis.spines[:].set_visible(False);axis.tick_params(length=0,labelsize=9)
    ax.legend(ncols=2,loc='upper left',bbox_to_anchor=(-.04,-.21),frameon=False,fontsize=9)
    fig.savefig(STUDY/'hard-pass-results.png',dpi=160,facecolor='white');plt.close(fig)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
