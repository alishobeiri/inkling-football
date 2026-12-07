"""Measure what the controlled defender can see immediately after an own-half turnover."""
from concurrent.futures import ProcessPoolExecutor

from match_store import load_match, save
from qualify_hard_demonstration_read import OUT as LAST
from qualify_coached_delivery import OUT as CHAMPION
from first_defender_at_loss import turnover

OUT=CHAMPION/'first-defender-after-an-own-half-loss'


def read_game(path):
    g=load_match(path)
    rows=g['decisions']+[dict(state=g['final_state'])]
    events=[]
    for t in range(1,len(rows)-1):
        d=turnover(rows,t)
        if not d:continue
        regained=None
        streak=0
        scored=False
        box=False
        for i in range(t+1,min(t+101,len(rows))):
            z=rows[i]['state']
            if z['score']!=rows[t]['state']['score']:
                scored=z['score'][1]>0
                break
            if z['mode']!='normal':break
            team=z['possession'][0]
            box |= team==1 and z['ball'][0]<-.7 and abs(z['ball'][1])<.24
            streak=streak+1 if team==0 else 0
            if streak==3:
                regained=i-t
                break
        events.append(dict(seed=g['seed'],tick=t,**d,regained=regained,goal=scored,box=box))
    return events


def totals(evs):
    return dict(events=len(evs),goals=sum(r['goal'] for r in evs),box=sum(r['box'] for r in evs),
                regained=sum(r['regained'] is not None for r in evs))


def main():
    OUT.mkdir(exist_ok=True)
    report={}
    cases=[]
    for name,ps in [('screen',sorted(CHAMPION.glob('screen-*/challenger/match-*.json'))),
                    ('confirmation',sorted(CHAMPION.glob('confirmation-*/challenger/match-*.json'))),
                    ('new',sorted(LAST.glob('screen-*/current/match-*.json')))]:
        assert len(ps)==40
        with ProcessPoolExecutor(2) as pool:
            group=[r for batch in pool.map(read_game,ps) for r in batch]
        cases.extend(group)
        report[name]=dict(all=totals(group),zones={})
        for depth,threshold in [('deep',20),('middle',35),('all',55)]:
            near=[r for r in group if r['depth']<=threshold]
            report[name]['zones'][depth]=dict(all=totals(near),same_shirt=totals([r for r in near if r['same_shirt']]),
               behind=totals([r for r in near if r['ahead_of_ball']>1]),
               help_closer=totals([r for r in near if r['helper_gap']+1<r['gap']]))
        save(OUT/'observations.json',dict(groups=report,records=cases))
        print(name,report[name]['all'],flush=True)


if __name__=='__main__':main()
