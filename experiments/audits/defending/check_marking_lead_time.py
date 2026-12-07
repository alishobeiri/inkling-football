"""Measure how much accurate warning survives waiting for the flight to confirm the same runner."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import median

from exposed_pass_receiver import HORIZON, actual, flight_update, menu
from match_store import load_match,save
from play_crowded_warning import read
from replay_mark_before_or_after_release import FIT, FLIGHT, GROUPS, OUT, events


def one(path):
    model=read(FIT/'model.json'); flight=read(FLIGHT/'model.json')
    game=load_match(path)
    rows=game['decisions']
    examples=[]
    for t,warning in events(game,model):
        receiver,age,danger=actual(rows,t)
        truth=receiver==warning['shirt']
        r=dict(seed=game['seed'],tick=t,shirt=warning['shirt'],estimated=warning['probability'],
               actual=receiver,receiver_correct=truth,open_receiver_correct=truth and danger,
               arrival=t+age if receiver>=0 else None,confirmed=None)
        for j in range(t+1,t+HORIZON+1):
            z=rows[j]['state']
            if (z['mode']!='normal' or z['score']!=rows[t]['state']['score'] or
                    z['possession'] not in ([-1,-1],[1,warning['passer']])):
                break
            if updated:=flight_update(rows[j-1]['state'],z,warning,flight):
                if menu(game,j,rows[j]['reply'],updated,j-t):
                    r['confirmed']=j
                break
        examples.append(r)
    return examples


def stats(rs,start):
    lead=[(r['arrival']-r[start])/10 for r in rs if r['open_receiver_correct']]
    return dict(warnings=len(rs),names_correct=sum(r['receiver_correct'] for r in rs),
                dangerous_receivers_correct=len(lead),median_lead_seconds=median(lead) if lead else None,
                correct_with_at_least_half_second=sum(v>=.5 for v in lead))


def main():
    result={}
    all_examples=[]
    for name,study,stage in GROUPS:
        paths=sorted(study.glob(f'{stage}-*/current/match-*.json'))
        assert len(paths)==40
        with ProcessPoolExecutor(3) as pool:
            rows=[r for batch in pool.map(one,paths) for r in batch]
        confirmed=[r for r in rows if r['confirmed'] is not None]
        result[name]=dict(early=stats(rows,'tick'),flight=stats(confirmed,'confirmed'))
        all_examples.extend(rows)
        save(OUT/'warning-lead-time.json',dict(groups=result,cases=all_examples))
        print(name,result[name],flush=True)


if __name__=='__main__':
    main()
