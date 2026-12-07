"""Test the recurring passing choice while chasing a goal on two unused groups of hard opponents."""
from collections import Counter,defaultdict
from random import Random
import shutil

from compare_clean_defenses import frozen_json
from finish_regain_pass_or_carry import KICK
from match_store import load_match
from play_counterattack_assignment import CURRENT,stage
from play_crowded_warning import read
from play_regain_return_matches import LIVE
from qualify_inkling import ROOT,file_hash
from regain_pass_or_carry import SYSTEM

OUT=LIVE/'while-level-or-behind'


def screen_trace():
    source=LIVE/'recurring'
    result=read(source/'screen.json');groups=defaultdict(Counter)
    for pair in result['pairs']:
        if pair['first'] is None:continue
        p=next(source.glob('screen-*/challenger/match-'+str(pair['seed'])+'.json'))
        score=load_match(p)['decisions'][pair['first']]['state']['score']
        key='ahead' if score[0]>score[1] else 'behind' if score[0]<score[1] else 'level'
        a,b=pair['current'],pair['challenger']
        groups[key].update(n=1,wins=int(b[0]>b[1])-int(a[0]>a[1]),
            clean_wins=int(b[0]>b[1]==0)-int(a[0]>a[1]==0),gf=b[0]-a[0],ga=b[1]-a[1])
    return groups


def main():
    dest=OUT/'player';dest.mkdir(parents=True,exist_ok=True)
    fs=read(CURRENT/'features.json')
    fs['lead_contact']['regain_match_read']=dict(system=SYSTEM,kick=read(KICK)['models']['raw'],
                                                 cooldown_ticks=50,only_when_not_leading=True)
    frozen_json(dest/'features.json',fs)
    for n in ('tactics.txt','sampler-checkpoint.txt'):
        if not (dest/n).exists():shutil.copyfile(CURRENT/n,dest/n)
        assert file_hash(dest/n)==file_hash(CURRENT/n)
    design=OUT/'design.json'
    if not design.exists():
        used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
        prior=read(LIVE/'design.json')
        used.update(n for k in ('screen','confirmation') for block in prior[k] for n in block)
        rng=Random('fresh hard football when level or behind at a regain');seeds=[]
        while len(seeds)<80:
            n=rng.randrange(30000000,1900000000)
            if n not in used and n%2==len(seeds)%2:seeds.append(n);used.add(n)
        frozen_json(design,dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],
            confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])],
            exploratory_first_change=screen_trace(),
            method='The unrestricted recurring prompt helped attack but lost clean wins. In an exploratory breakdown the first change when level performed better than the first change when ahead. On entirely unused kickoffs, offer the same two buttons at most once per five seconds only when level or behind. Retain the current leading policy. Require the same paired wins, clean wins, concessions and goal difference criteria in two independent forties.'))
    d=read(design);results={}
    for group in ('screen','confirmation'):
        r=stage(group,d[group],root=OUT,participant=dest,tag_name='regain_match_read')
        for p in OUT.glob(group+'-*/challenger/match-*.json'):
            for row in load_match(p)['decisions']:
                if 'regain_match_read' in row:assert row['state']['score'][0]<=row['state']['score'][1]
        results[group]=r
        if not r['passed']:break
    report=dict(qualified=len(results)==2 and all(r['passed'] for r in results.values()),candidate='only when level or behind',
                stages={k:r['totals'] for k,r in results.items()})
    frozen_json(OUT/'decision.json',report);print(report,flush=True)


if __name__=='__main__':
    main()
