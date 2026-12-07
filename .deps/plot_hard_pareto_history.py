"""Plot fixed-size hard-match records and the win / clean-win Pareto frontier."""
from collections import Counter,defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as dates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from match_store import save

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'runs';DEST=RUNS/'charts';TZ=ZoneInfo('America/Los_Angeles')


def read(path):
    return json.loads(path.read_text())


def identity(folder,settings):
    files=['features.json','tactics.txt','player.txt','sampler-checkpoint.txt']
    config=[sha256((folder/name).read_bytes()).hexdigest() if (folder/name).is_file() else None for name in files]
    config.extend([settings.get(k) for k in ('interval','view','action_set','sampler_checkpoint')])
    return sha256(json.dumps(config).encode()).hexdigest()


def logged_score(path):
    # The stored final observation follows the long array of decisions.
    with path.open('rb') as h:
        header=h.read(500);h.seek(-min(16384,path.stat().st_size),2);tail=h.read().rstrip()
    assert int(re.search(rb'"seed":\s*(\d+)',header)[1])==int(path.stem[6:])
    if not re.search(rb'"finished":\s*true\s*}$',tail):return
    final=re.search(rb'"frames":\s*3001\s*,\s*"score":\s*(\[\s*\d+\s*,\s*\d+\s*\])\s*,\s*"final_state":\s*(\{.*?\})\s*,\s*"finished"',tail)
    if not final:return
    score=json.loads(final[1]);state=json.loads(final[2])
    assert score==state['score'] and state['steps_left']==0
    return tuple(score)


def collect():
    batches=[];folder_ids={}
    for f in RUNS.rglob('settings.json'):
        cfg=read(f);d=f.parent
        if cfg.get('scenario')!='11_vs_11_hard_stochastic':continue
        files=list(d.glob('match-*.json'))
        if len(files)<20:continue
        # Only finished cohorts. Require the score summary, the replay proof,
        # or a complete seed manifest for the early benchmark.
        cert=d/'verified-decisions.json';summary=d/'summary.json';manifest=d.parent/'frozen.json'
        if not (cert.is_file() or summary.is_file() or manifest.is_file()):continue
        ss={int(q.stem[6:]):logged_score(q) for q in files}
        if any(x is None for x in ss.values()):continue
        if summary.is_file():
            if Counter(map(tuple,read(summary)['scores']))!=Counter(ss.values()):continue
        if cert.is_file():
            proofs={r['seed']:tuple(r['score']) for r in read(cert) if r['frames']==3001 and r['verified_decisions']==3001}
            if proofs!=ss:continue
        elif not summary.is_file():
            if set(read(manifest).get('seeds',[]))!=set(ss):continue
        key=identity(d,cfg);folder_ids[d]=key
        batches.append((max(q.stat().st_mtime for q in files),str(d.relative_to(ROOT)),key,ss))
    groups=defaultdict(dict);points=defaultdict(list)
    for stamp,folder,key,scores in sorted(batches):
        for seed,sc in sorted(scores.items()):
            played=groups[key]
            if seed in played:
                assert played[seed]['score']==list(sc),(folder,seed)
                continue
            played[seed]=dict(seed=seed,score=list(sc),source=folder)
            if len(played) in (20,80):
                matches=list(played.values());n=len(matches);pairs=[r['score'] for r in matches]
                points[n].append(dict(policy=key,time=datetime.fromtimestamp(stamp,TZ).isoformat(),
                    wins=sum(a>b for a,b in pairs),clean=sum(a>b==0 for a,b in pairs),n=n,games=matches))
    sel=RUNS/'hard-development/defensive-reinforcement-01';profile=sel/read(sel/'selection.json')['player']
    matches=[key for folder,key in folder_ids.items() if (folder/'features.json').read_bytes()==(profile/'features.json').read_bytes()
             and (folder/'sampler-checkpoint.txt').is_file() and (folder/'sampler-checkpoint.txt').read_bytes()==(profile/'sampler-checkpoint.txt').read_bytes()]
    assert len(set(matches))==1
    return points,matches[0]


def frontier(points):
    return sorted({(p['wins'],p['clean']) for p in points if not any(
        q['wins']>=p['wins'] and q['clean']>=p['clean'] and (q['wins']>p['wins'] or q['clean']>p['clean']) for q in points)})


def plot(points,selected):
    fig,(history,ax)=plt.subplots(1,2,figsize=(12.4,5.5),gridspec_kw={'width_ratios':[1.7,1]})
    fig.subplots_adjust(left=.065,right=.97,top=.77,bottom=.25,wspace=.25)
    ink='#18323d';muted='#516770';blue='#1d5c7a';green='#147865';gold='#b66627'
    fig.text(.065,.93,'Inkling’s hard-match win-rate frontier',size=20,weight='bold',color=ink)
    fig.text(.065,.86,'Full 11v11 matches against the hard CPU. A clean win is a win with zero goals conceded.',size=11,color=muted)
    records=max(datetime.fromisoformat(p['time']) for ps in points.values() for p in ps)
    for n,col,key,label,style in [(20,'#919ca3','wins','Best win rate · 20 games','--'),
                                 (80,blue,'wins','Best win rate · 80 games','-'),(80,green,'clean','Best clean-win rate · 80 games','-')]:
        ts=[];ys=[];best=-1
        for p in points[n]:
            if p[key]<=best:continue
            best=p[key];ts.append(datetime.fromisoformat(p['time']));ys.append(best/n)
        history.step(ts+[records],ys+[ys[-1]],where='post',lw=2,ls=style,color=col,label=label)
        history.scatter(ts,ys,s=15,color=col,zorder=3)
    history.set_ylim(0,1.035);history.set_yticks([0,.25,.5,.75,1]);history.yaxis.set_major_formatter(PercentFormatter(1,0))
    history.xaxis.set_major_locator(dates.DayLocator(tz=TZ));history.xaxis.set_major_formatter(dates.DateFormatter('%b %d',tz=TZ))
    history.set_xlabel('Cohort completion date · Pacific time',fontsize=9,color=muted)
    history.set_title('Best observed by date',loc='left',color=ink,weight='bold',fontsize=12)
    history.legend(loc='lower right',fontsize=8.2,frameon=False)
    ps=points[80];eligible=frontier(ps);current=next(p for p in ps if p['policy']==selected)
    ax.scatter([p['wins']/80 for p in ps],[p['clean']/80 for p in ps],s=31,c='#bbcad0',edgecolors='white')
    xs,ys=zip(*eligible);ax.plot([x/80 for x in xs],[y/80 for y in ys],ls=':',color=green,lw=1)
    ax.scatter([x/80 for x in xs],[y/80 for y in ys],s=52,color=green,label='Pareto frontier',zorder=4)
    ax.scatter(current['wins']/80,current['clean']/80,marker='*',s=170,color=gold,edgecolor='white',lw=.6,zorder=5,label='Active player')
    ax.set_title('Win rate versus clean wins',loc='left',color=ink,weight='bold',fontsize=12)
    ax.set_xlabel('Wins / first 80 distinct games',fontsize=9,color=muted)
    ax.set_ylabel('Clean wins / 80',fontsize=9,color=muted)
    ax.xaxis.set_major_formatter(PercentFormatter(1,0));ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.margins(x=.17,y=.24);ax.legend(loc='lower right',fontsize=8,frameon=False)
    for a in (history,ax):
        a.grid(axis='y',alpha=.55,color='#cfdbdf');a.set_axisbelow(True);a.spines[:].set_visible(False);a.tick_params(length=0,colors=muted,labelsize=9)
    fig.text(.065,.105,f"{len(points[20])} configurations reached 20 games and {len(ps)} reached 80. Each seed counts once per configuration. Draws count in the denominator.",size=8.7,color=muted)
    fig.text(.065,.06,'Different configurations can face different seeds. Frontier points have no competitor at least as good on both rates and strictly better on one.',size=8.7,color=muted)
    fig.savefig(DEST/'hard-pareto-win-rate-over-time.png',dpi=175,facecolor='white');plt.close(fig)
    save(DEST/'hard-pareto-win-rate-over-time.json',dict(timezone=str(TZ),active_policy=selected,frontier_80=eligible,points=points))
    print('profiles',[(n,len(ps)) for n,ps in points.items()],'frontier',eligible,'selected',(current['wins'],current['clean']),
          'peak20',max(p['wins'] for p in points[20]),flush=True)


if __name__=='__main__':plot(*collect())
