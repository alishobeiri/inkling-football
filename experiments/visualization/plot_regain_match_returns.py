"""Plot measured pass advantages across our half and the real full-match comparison."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Arc,Rectangle
import numpy as np

from finish_regain_pass_or_carry import OUT
from match_store import load_match,save
from play_crowded_warning import read
from score_regain_match_policy import HELD,all_paths,data
from shot_preparation import metres


def main():
    paths=all_paths();cells=[[[] for _ in range(3)] for _ in range(3)]
    for group in HELD:
        by_seed={int(p.stem[6:]):p for p in paths[group]}
        for r in data(group):
            if not r['tag']:continue
            g=load_match(by_seed[r['seed']]);x,y=metres(g['decisions'][r['tick']]['state']['ball'])
            col=int(np.clip(np.searchsorted([-36.27,-18.13],x),0,2));row=int(np.clip(np.searchsorted([-11.33,11.33],y),0,2))
            values=r['delta'];cells[row][col].append(values[0]-values[1])
    derived=[[dict(n=len(v),mean=float(np.mean(v)) if v else None,total=int(sum(v))) for v in row] for row in cells]
    save(OUT/'field-return-bands.json',dict(held_groups=HELD,measure='Final goal difference for pass minus carry from the same position',cells=derived))
    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.4),gridspec_kw={'width_ratios':[1,1.1]})
    fig.subplots_adjust(left=.075,right=.98,top=.74,bottom=.22,wspace=.52)
    fig.text(.04,.916,'When a pass out of pressure helps at full time',fontsize=17.5,weight='bold',color='#193441')
    fig.text(.04,.835,'Single-player Inkling Mini 2 against the hard 11v11 opponent',fontsize=11,color='#45606b')
    vals=np.array([[r['mean'] if r['mean'] is not None else np.nan for r in row] for row in derived])
    bound=max(1.,np.nanmax(np.abs(vals)))
    im=a.imshow(vals,origin='upper',extent=(-54.4,0,34,-34),aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(0,-bound,bound))
    a.set_xlim(-54.4,0);a.set_ylim(34,-34)
    for col in range(3):
        for row in range(3):
            v=derived[row][col];x=-54.4+(col+.5)*54.4/3;y=-34+(row+.5)*68/3
            if v['n']:
                color='white' if abs(v['mean'])/bound>.60 else '#112836'
                a.text(x,y-1.3,f"{v['mean']:+.2f}",ha='center',va='center',fontsize=12,color=color,weight='semibold')
                a.text(x,y+3.3,f"{v['n']} pairs",ha='center',va='center',fontsize=8,color=color)
    for x in (-36.27,-18.13):a.axvline(x,color='#f5f6f4',alpha=.6,lw=.8)
    for y in (-11.33,11.33):a.axhline(y,color='#f5f6f4',alpha=.6,lw=.8)
    a.add_patch(Rectangle((-54.4,-20.2),16.5,40.4,fill=False,edgecolor='#708284',lw=1))
    a.add_patch(Rectangle((-54.4,-9.2),5.5,18.4,fill=False,edgecolor='#708284',lw=1))
    a.add_patch(Arc((0,0),18.3,18.3,theta1=90,theta2=270,color='#708284',lw=1))
    a.set_yticks([]);a.set_xticks([-54.4,0],['Our goal','Halfway'])
    a.set_title('Pass minus carry in final goal difference',fontsize=11,loc='left',pad=8,weight='semibold')
    a.set_xlabel('Positive favors passing. Negative favors carrying.',fontsize=8.5)
    report=read(OUT/'iteration-results.json')['full_match_trials']
    labels={'recurring':'Repeated pass choice','one-off':'One pass choice','while-level-or-behind':'Tied or trailing',
            'first-touch-turn':'First-touch turn','uncertain-outlet':'Outlet uncertainty',
            'outlook':'Possession outlook','agreement':'Both prompts agree'}
    rows=[]
    for name,label in labels.items():
        if name not in report:continue
        for stage,comparison in report[name]['full_matches'].items():
            title=label+' (repeat)' if stage=='confirmation' else label
            rows.append((title,comparison['totals']))
    for i,(_,scores) in enumerate(rows):
        y=len(rows)-i-1
        for arm,offset,fill in [('current',.14,'#95aeb8'),('challenger',-.14,'#185c76')]:
            s=scores[arm];count=s['clean_wins']
            b.barh(y+offset,count,height=.23,color=fill)
            b.text(count+.3,y+offset,str(count),va='center',fontsize=8,color='#244452')
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color='#95aeb8',label='Current'),Patch(color='#185c76',label='Trial')],
             loc='lower right',frameon=False,fontsize=8)
    b.set_title('Wins without conceding on paired kickoffs',fontsize=11,loc='left',pad=8,weight='semibold')
    b.set_yticks(range(len(rows)),[r[0] for r in reversed(rows)]);b.set_xlim(0,40)
    b.set_xlabel('Clean wins out of 40 hard matches in each comparison',fontsize=9);b.set_xticks(range(0,41,10))
    b.set_axisbelow(True);b.grid(axis='x',color='#e1e7e8',lw=.8)
    for ax in (a,b):
        ax.tick_params(length=0,pad=5,labelsize=9,labelcolor='#324954')
        for spine in ax.spines.values():spine.set_visible(False)
    n=sum(r['n'] for row in derived for r in row)
    fig.text(.04,.065,f"Map uses {n} held-out regains. The options start from identical positions. Zone averages describe this sample and can be noisy.",fontsize=8.7,color='#455e67')
    fig.savefig(OUT/'full-time-pass-value.png',dpi=175,facecolor='white');plt.close(fig)


if __name__=='__main__':
    main()
