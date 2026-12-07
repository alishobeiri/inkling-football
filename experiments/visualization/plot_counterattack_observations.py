"""Show held-out observations of counterattacks and physical ground-pass contact."""
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit_counterattack_exposure import OUT
from measure_first_touch_kick_window import OUT as PHASE
from play_crowded_warning import read


def main():
    cohorts=read(OUT/'calibration.json')['cohorts']
    risk=[Counter() for _ in range(4)]
    for name in ('current_validation','current_confirmation'):
        for total,row in zip(risk,cohorts[name]['cover']['tiers'],strict=True):
            total.update({k:row[k] for k in ('n','goals','box')})
    phases={}
    for cohort in ('validation','confirmation'):
        for k,v in read(PHASE/(cohort+'.json'))['phases'].items():
            phases.setdefault(k,Counter()).update(v)
    order=['challenging','stumbling','running','controlling','trapping']
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.7))
    fig.subplots_adjust(left=.10,right=.96,top=.71,bottom=.16,wspace=.46)
    fig.text(.045,.927,'What Inkling can read on a change of possession',fontsize=17,weight='bold',color='#203341')
    fig.text(.045,.847,'Measured on two held-out groups of 40 hard opponents.',fontsize=11,color='#415663')
    a,b=axes
    a.set_title('After the opponent intercepts',loc='left',weight='semibold',fontsize=12,pad=10)
    names=['Lowest risk','Second','Third','Highest risk']
    for i,(label,c) in enumerate(zip(names,risk,strict=True)):
        y=3-i;rate=100*c['box']/c['n']
        a.barh(y,rate,height=.43,color='#416e88')
        a.text(rate+.65,y,f"{rate:.0f}% · {c['goals']} goals",va='center',fontsize=9)
    a.set_xlim(0,44);a.set_yticks(range(4),list(reversed(names)))
    a.set_xlabel('Opponent reached our box or scored (%)',fontsize=9)
    b.set_title('When we press ground pass on a regain',loc='left',weight='semibold',fontsize=12,pad=10)
    for i,k in enumerate(order):
        c=phases[k];y=len(order)-1-i
        rate=100*c['kick']/c['n']
        b.barh(y,rate,height=.43,color='#af632c')
        b.text(rate+1.2,y,f"{c['kick']}/{c['n']}",va='center',fontsize=9)
    b.set_xlim(0,100);b.set_yticks(range(len(order)),[k.capitalize() for k in reversed(order)])
    b.set_xlabel('Requested kick made contact (%)',fontsize=9)
    for ax in axes:
        ax.set_axisbelow(True);ax.grid(axis='x',color='#e0e6e8',linewidth=.8)
        ax.tick_params(length=0,labelcolor='#374751',labelsize=9)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.045,.03,'Risk groups each contain about 536 turnovers. Motion counts use native kick contacts within the tested five-second sequences.',fontsize=8,color='#4c606a')
    fig.savefig(OUT/'turnover-risk-and-kick-contact.png',dpi=165,facecolor='white');plt.close(fig)


if __name__=='__main__':main()
