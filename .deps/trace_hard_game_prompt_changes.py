"""Separate the first changed action on matched hard fixtures from later prompt interventions."""
from collections import Counter, defaultdict

from bootstrap_support_role import wait
from match_store import load_match, save
from play_crowded_warning import read
from qualify_hard_demonstration_read import OUT
from replay_hard_game_choices import measures


def main():
    wait(OUT/'screen.json')
    rows=[]
    choice_counts=Counter()
    for pair in read(OUT/'screen.json')['pairs']:
        seed=pair['seed']
        current, candidate=[load_match(next(OUT.glob(f'screen-*/{arm}/match-{seed}.json'))) for arm in ('current','challenger')]
        r0,r1=current['decisions'],candidate['decisions']
        for r in r1:
            tag=r.get('hard_game_read')
            if tag and tag['original']!=r['reply']:
                choice_counts[tag['original']+' to '+r['reply']] += 1
        t=pair['first']
        if t is None:continue
        start=r0[t]['state']
        assert start==r1[t]['state'] and r1[t]['hard_game_read']['original']==r0[t]['reply']!=r1[t]['reply']
        end=min(t+80,len(r1))
        for j in range(t+1,end):
            later=r1[j].get('hard_game_read')
            if later and later['original']!=r1[j]['reply']:
                end=j
                break
        def suffix(game):
            states=[r['state'] for r in game['decisions'][t+1:end+1]]
            if end==len(game['decisions']):states.append(game['final_state'])
            assert len(states)==end-t
            return measures(states,start)
        rows.append(dict(seed=seed,tick=t,side=start['possession'][0],ball_x=start['ball'][0],
            usual=r0[t]['reply'],selected=r1[t]['reply'],seconds=(end-t)/10,
            baseline=suffix(current),candidate=suffix(candidate),final=[current['score'],candidate['score']]))
    totals={}
    for side,name in ((None,'all'),(0,'ours'),(1,'theirs'),(-1,'loose')):
        chosen=[r for r in rows if side is None or r['side']==side]
        arms=defaultdict(Counter)
        for r in chosen:
            for arm in ('baseline','candidate'):arms[arm].update(r[arm])
        totals[name]=dict(matches=len(chosen),seconds=round(sum(r['seconds'] for r in chosen),1),outcomes=arms)
    save(OUT/'first-changed-action.json',dict(summary=totals,changes=choice_counts,records=rows))
    print(totals['all'],flush=True)


if __name__=='__main__':main()
