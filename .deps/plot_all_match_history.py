"""Plot the complete sequence of recorded matches, including developmental runs."""
from collections import Counter,defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path
import json
import re
from shutil import copyfile
from time import time
from zoneinfo import ZoneInfo

from match_store import save

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'runs';DEST=RUNS/'charts';TZ=ZoneInfo('America/Los_Angeles')
LEVELS={'11_vs_11_easy_stochastic':'Easy','11_vs_11_stochastic':'Medium','11_vs_11_hard_stochastic':'Hard'}
COL={'All':'#21567b','Easy':'#399069','Medium':'#4974a5','Hard':'#b75a38','Academy':'#86709b'}


def read(f):return json.loads(f.read_text())


def full_record(f,round_game=False):
    with f.open('rb') as h:
        header=h.read(480);h.seek(-min(20000,f.stat().st_size),2);tail=h.read().strip()
    hit=re.search(rb'"frames":\s*(\d+)\s*,\s*"score":\s*(\[\s*\d+\s*,\s*\d+\s*\])\s*,\s*"final_state":\s*(\{.*?\})\s*,\s*"finished"',tail)
    if hit:
        if not re.search(rb'"finished":\s*true\s*}$',tail):return
        n=int(hit[1]);score=json.loads(hit[2]);final=json.loads(hit[3]);seed=int(re.search(rb'"seed":\s*(\d+)',header)[1])
    else:
        game=read(f)
        if not game['finished']:return
        n=game['frames'];score=game['score'];final=game['final_state'];seed=game['seed']
    assert score==final['score'] and (round_game or int(f.stem[6:])==seed)
    return seed,n,score


def collect():
    cutoff=time()
    folders={}
    for f in RUNS.rglob('settings.json'):
        cfg=read(f)
        if cfg.get('scenario') in LEVELS:folders[f.parent]=LEVELS[cfg['scenario']]
    for f in RUNS.glob('*/config.json'):
        scenario=read(f).get('scenario','')
        if scenario in LEVELS or scenario.startswith('academy_'):
            for d in f.parent.glob('round-*'):folders[d]=LEVELS.get(scenario,'Academy')
    rows=[];excluded=Counter();seen=set();crosschecks=0
    for folder,level in sorted(folders.items()):
        is_round=folder.name.startswith('round-')
        if folder.name=="match" and folder.parent.name=="normal-match-runner" and (folder.parent/"result.json").exists():
            # These saved replays reproduce a scored fixture to verify the production entry point.
            excluded['normal-runner parity replays']+=sum(1 for _ in folder.glob('match-*.json'))
            continue
        for f in sorted(folder.glob('match-*.json')):
            stat=f.stat()
            if stat.st_mtime>cutoff:continue
            identity=(stat.st_dev,stat.st_ino)
            if identity in seen:excluded['same file linked twice']+=1;continue
            seen.add(identity)
            r=full_record(f,is_round)
            if not r:excluded['unfinished match records']+=1;continue
            seed,frames,score=r
            assert level=='Academy' or frames==3001,(f,frames)
            pg=folder/f'progress-{seed}.json'
            if pg.exists():
                result=read(pg)
                if result['finished']:
                    assert tuple(result['score'])==tuple(score) and result['frame']==frames
                    crosschecks+=1
            rows.append(dict(time=stat.st_mtime,level=level,score=score,seed=seed,frames=frames,source=str(f.relative_to(ROOT))))
    rows.sort(key=lambda r:(r['time'],r['source']))
    return rows,dict(excluded),crosschecks


def rates(rows,n):
    import numpy as np
    ys=np.array([[a>b,a>b==0] for a,b in (r['score'] for r in rows)],dtype=float)
    end=np.arange(1,len(ys)+1);start=np.maximum(0,end-n)
    sums=np.vstack((np.zeros(2),np.cumsum(ys,axis=0)))
    return (sums[end]-sums[start])/(end-start)[:,None]


def totals(rows):
    sc=[r['score'] for r in rows]
    return dict(games=len(sc),wins=sum(a>b for a,b in sc),draws=sum(a==b for a,b in sc),
                losses=sum(a<b for a,b in sc),clean_wins=sum(a>b==0 for a,b in sc))


def step_record(ax,x,values,window):
    import numpy as np
    if len(values)<window:return
    valid=values[window-1:];where=x[window-1:]
    ax.step(where,np.maximum.accumulate(valid),where='post',color='#725889',lw=1.25,ls='--',zorder=4)


def refresh_explorer(rows):
    path=DEST/'football-match-explorer.html'
    if not path.is_file():return
    levels=['Academy','Easy','Medium','Hard']
    games=[[int(r['time']),levels.index(r['level']),*r['score'],r['seed']] for r in rows]
    replacement=json.dumps(games,separators=(',',':'))
    doc,n=re.subn(r'(<script type="application/json" data-games>).*?(</script>)',
                  lambda hit:hit[1]+replacement+hit[2],path.read_text(),count=1,flags=re.S)
    assert n==1 and len(doc.encode())<1_000_000
    path.write_text(doc)


def difficulty_markers(rows):
    spans=[];start=1
    for name,games in groupby(rows,key=lambda r:r['level']):
        size=sum(1 for _ in games);spans.append((start,start+size-1,name,size));start+=size
    early=[(next(s for s,_,name,_ in spans if name==level),level+' starts',level) for level in ('Medium','Easy','Hard')]
    long=[s for s in spans if s[3]>=1000 and s[2] in ('Easy','Medium','Hard')]
    marks=list(early);early_end=max(m[0] for m in early)
    for index,(s,e,name,_) in enumerate(long):
        if s>early_end:marks.append((s,name+' only',name))
        if index+1<len(long) and e+1>early_end and long[index+1][0]>e+1:
            mixed={d for pos,_,d,_ in spans if e<pos<long[index+1][0]}
            if mixed=={'Medium','Hard'}:marks.append((e+1,'Hard + medium','Mixed'))
    return sorted(marks)


def plot(rows,excluded,checks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter,FuncFormatter
    import numpy as np
    n=len(rows);x=np.arange(1,n+1);window=100;by=defaultdict(list)
    for j,r in enumerate(rows):by[r['level']].append((j+1,r))
    fig=plt.figure(figsize=(13.8,9.6))
    grid=fig.add_gridspec(3,2,left=.079,right=.97,bottom=.105,top=.825,hspace=.74,wspace=.20,height_ratios=[3.0,1,1])
    top=grid[0,:].subgridspec(3,1,height_ratios=[1.35,4.0,1.03],hspace=.045)
    labels=fig.add_subplot(top[0]);ax=fig.add_subplot(top[1],sharex=labels);opponents=fig.add_subplot(top[2],sharex=ax)
    colors={'win':'#19597b','clean':'#16836d','frontier':'#725889'}
    fig.text(.07,.935,'Inkling football · the complete match history',fontsize=23,weight='bold',color='#193744')
    t=totals(rows);first,last=[datetime.fromtimestamp(z['time'],TZ).strftime('%b %d') for z in (rows[0],rows[-1])]
    fig.text(.07,.876,f"{n:,} completed games and drills   ·   {t['wins']:,} wins, {t['draws']:,} draws, {t['losses']:,} losses   ·   {first}–{last}, Pacific time",fontsize=11.5,color='#47616e')
    view=rates(rows,window)
    ax.plot(x,view[:,0],color=colors['win'],lw=1.5)
    ax.plot(x,view[:,1],color=colors['clean'],lw=1.15)
    step_record(ax,x,view[:,0],window)
    dates_at={}
    for i,r in enumerate(rows,1):dates_at.setdefault(datetime.fromtimestamp(r['time'],TZ).date(),i)
    for day,i in dates_at.items():
        ax.annotate(day.strftime('%b %d'),(i,.025),xytext=(3,3),textcoords='offset points',fontsize=7.5,color='#687d85')
    labels.set_title('All games in completion order',loc='left',fontsize=12,weight='bold',pad=8)
    labels.set_ylim(0,1);labels.axis('off')
    last_right=-1.
    for pos,title,level in difficulty_markers(rows):
        color=COL.get(level,'#785980')
        ax.axvline(pos,color=color,lw=1.22,ls='--' if level in ('Hard','Mixed') else '-',alpha=.84,zorder=3)
        if level!='Hard':continue
        # Fans out the close early markers; each leader ends at the exact match index.
        label_left=max((pos-.5)/n+.003,last_right+.014)
        label_left=min(.91,label_left);last_right=label_left+.093
        height=.5
        labels.annotate(f'{title}\n#{pos:,}',xy=(pos,.005),xycoords=('data','axes fraction'),
            xytext=(label_left,height),textcoords='axes fraction',ha='left',va='center',fontsize=8.1,
            color=color,weight='semibold',linespacing=1.04,
            arrowprops=dict(arrowstyle='-',color=color,lw=.8,shrinkA=2,shrinkB=0,
                            connectionstyle='angle,angleA=180,angleB=90,rad=0'))
    ax.legend(handles=[Line2D([],[],color=colors['win'],label='Win rate'),Line2D([],[],color=colors['clean'],label='Clean-win rate'),
                       Line2D([],[],color=colors['frontier'],ls='--',label='Best win rate over 100 consecutive games')],loc='lower right',bbox_to_anchor=(1,.08),ncol=3,fontsize=8,frameon=True,framealpha=.94)
    ax.set_xlim(.5,n+.5);ax.tick_params(axis='x',labelbottom=False)
    # A separate lane for each opponent preserves overlapping/interleaved runs at print scale.
    lanes={'Easy':2,'Medium':1,'Hard':0}
    segments={name:[] for name in lanes};cursor=1
    for level,group in groupby(rows,key=lambda r:r['level']):
        length=sum(1 for _ in group)
        if level in lanes:segments[level].append((cursor-.5,length))
        cursor+=length
    assert cursor==n+1
    for level,y in lanes.items():
        opponents.axhline(y,lw=.55,color='#e1e7e9',zorder=0)
        opponents.broken_barh(segments[level],(y-.29,.58),facecolors=COL[level],edgecolors='none',zorder=2)
    # Twenty easy fixtures span less than four pixels on the overview. Mark their location explicitly.
    easy_ids=[j for j,_ in by['Easy']]
    if easy_ids:
        center=float(np.mean(easy_ids));opponents.plot(center,lanes['Easy'],marker='D',ms=5,color=COL['Easy'],zorder=3)
    opponents.set_ylim(-.55,2.55);opponents.set_yticks([0],['Hard'])
    opponents.tick_params(axis='y',labelcolor=COL['Hard'])
    opponents.set_xlabel('Completed game number',fontsize=9)
    opponents.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}'))
    opponents.spines[:].set_visible(False);opponents.tick_params(length=0,pad=4,labelsize=8)
    axes=[ax]
    for position,level in enumerate(('Easy','Medium','Hard','Academy')):
        a=fig.add_subplot(grid[1+position//2,position%2]);axes.append(a)
        games=[r for _,r in by[level]];s=totals(games);v=rates(games,window);u=np.arange(1,len(games)+1)
        a.plot(u,v[:,0],color=COL[level],lw=1.35);a.plot(u,v[:,1],color=colors['clean'],lw=.85,alpha=.7,ls=':')
        a.set_xlim(.5,len(u)+.5);a.xaxis.set_major_formatter(FuncFormatter(lambda h,_:f'{h:,.0f}'))
        panel_label={'Easy':'CPU difficulty 0.05','Medium':'CPU difficulty 0.60'}.get(level,level)
        a.set_title(f"{panel_label}   ·   {s['wins']:,} wins in {s['games']:,}  ({s['wins']/s['games']:.1%})",loc='left',color=COL[level],weight='bold',fontsize=10.5)
        a.set_xlabel('Games at this difficulty' if level!='Academy' else 'Completed empty-goal drills',fontsize=8)
    for a in axes:
        a.set_ylim(-.025,1.055);a.set_yticks([0,.5,1]);a.yaxis.set_major_formatter(PercentFormatter(1,0))
        a.spines[:].set_visible(False);a.grid(axis='y',color='#dae2e5',lw=.75);a.set_axisbelow(True);a.tick_params(length=0,pad=3,labelsize=8,color='#576c74')
    fig.text(.079,.035,'The colored rows mark each 11v11 opponent. Rates use the last 100 games on each panel, or all available before 100. Draws count in the denominator.',fontsize=9,color='#4c6571')
    dest=DEST/'all-games-win-rate-over-time.png';fig.savefig(dest,dpi=160,facecolor='white');plt.close(fig)
    copyfile(dest,DEST/'all-games-difficulty-transitions.png')
    statistics={g:totals([r for _,r in v]) for g,v in by.items()}
    save(DEST/'all-games-win-rate-over-time.json',dict(method='One finished archived match per run/seed; repeated seeds played in other runs remain. Full 11v11 games last 3001 frames. Include completed academy drills as a separate category. Order by archived match completion timestamp. Training branches lack a full match record. Rate windows include draws.',timezone=str(TZ),window=window,excluded=excluded,progress_score_crosschecks=checks,all=t,by_difficulty=statistics,games=rows))
    refresh_explorer(rows)
    print(t,statistics,'excluded',excluded,'crosschecks',checks,flush=True)


if __name__=='__main__':plot(*collect())
