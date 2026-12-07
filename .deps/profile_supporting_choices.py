"""Measure the legal ground outlets that can be chosen after an offside warning."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,re
from compare_leading_offsides import OUT
from match_store import load_match,save
from protect_lead_pass import policy
from pass_review import warning_for_choice,followup
from offside_guard import onside_outlet
from passing_targets import receivers,held_key
from moving_offside import projection
from onside_passing import margin
from math import dist
from tactical_context import xy

def read(base,i):
    rows=base['decisions'];r=rows[i];s=r['state'];n=s['active']
    if not n or s['mode']!='normal' or s['possession']!=[0,n] or not r.get('proposed_reply'):return
    w=warning_for_choice(base,i)
    if not w:return
    hit=re.search(r'(?:^|\s)(\S)=(?:turn toward|short pass toward) supporting #(\d+)',w[0])
    if not hit:return
    k,shirt=hit[1],int(hit[2])
    if max(margin(s,shirt),projection(s,shirt,4),projection(s,shirt,8))>-.8:return
    dist_m=min(dist(xy(s['ours'][n]),xy(p))*54.4 for p,on in zip(s['theirs'],s['theirs_active']) if on)
    if k!='p' and dist_m<3.5:return
    return w[0],dict(k=k,shirt=shirt,gap=dist_m)
def one(args):
    p,ref=args;g=load_match(p);rs=g['decisions'];calls={w['decision'] for w in json.loads(ref.read_text())['offsides'] if w['awarded_to']==1}
    data=[]
    for i,r in enumerate(rs):
        if not r.get('proposed_reply') or r.get('proposed_reply')==r['reply']:continue
        f=read(policy(g,i),i)
        if not f:continue
        _,f=f;n=r['state']['active'];event='unresolved'
        for j in range(i+1,min(len(rs),i+56)):
            s=rs[j]['state'];side,num=s['possession']
            if j-1 in calls:event='offside';break
            if s['mode']!='normal' or s['score']!=r['state']['score']:event='stoppage';break
            if side==1:event='intercepted';break
            if side==0 and num!=n:event='completed';break
        data.append(dict(seed=g['seed'],tick=i,original=r['proposed_reply'],action=r['reply'],outcome=event,**f))
    return data
def main():
    dst=OUT/'early-onside-ground-pass/consequence-wording';dst.mkdir(exist_ok=True,parents=True)
    for stage in ('development','confirmation'):
        pairs=[(p,OUT/stage/'referee'/('medium-score-'+p.name)) for p in sorted((OUT/stage/'medium/score').glob('match-*.json'))]
        with ProcessPoolExecutor(max_workers=2) as pool:rs=[r for items in pool.map(one,pairs) for r in items]
        cnt={a:Counter(e['outcome'] for e in rs if (e['k']==e['action'])==a) for a in (True,False)}
        save(dst/(stage+'-support-choice.json'),dict(followed=cnt[True],other_choice=cnt[False],events=rs));print(stage,cnt,flush=True)
if __name__=='__main__':main()
