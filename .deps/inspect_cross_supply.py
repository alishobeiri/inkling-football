"""Count open-play wide possessions, runners available for crosses, and safe passes out to a winger."""
from collections import Counter
from pathlib import Path
from math import dist
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_hard_final_pass import HARD,NEW,MEDIUM
from crossing_play import crossing_stats
from match_store import load_match,save
from possession_routes import cross_choices,rival_positions
from onside_passing import margin
from tactical_context import xy,lane_gap,direction
from passing_targets import receivers,receiver_on_heading
from compare_possession_routes import OUT

def wide_outlet(s,previous):
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or not .14<s["ball"][0]<.72 or abs(s["ball"][1])*83.6>17:
        return
    x,y,targets=receivers(s,previous)
    worlds=rival_positions(s)
    for j,rx,ry in targets:
        if (not j or margin(s,j)>-.55 or not .45<rx<.94 or not 16<abs(ry)*54.4<31 or
                (abs(ry)-abs(y))*54.4<7 or (rx-x)*54.4 < -3):
            continue
        end=rx,ry
        length=dist((x,y),end)*54.4
        kick='p' if length<19 else 'l'
        head=direction(end,(x,y))
        if length>32 or head=='5' or receiver_on_heading(x,y,targets,head,.16 if kick=='p' else .38)[0]!=j:continue
        if min(dist(end,r)*54.4 for world in worlds for r in world)<4:continue
        if min(lane_gap((x,y),end,world)*54.4 for world in worlds)<2.15:continue
        supporters=[t for t,tx,ty in targets if t not in (0,j) and tx>.47 and abs(ty)*54.4<15 and margin(s,t)<.6]
        if supporters:return j,head,kick,supporters[0]

def run():
    res={}
    for level,dirs in (('hard',(HARD,NEW/'hard/usual')),('medium',(MEDIUM,NEW/'medium/usual'))):
        cs=Counter()
        for d in dirs:
            for p in sorted(d.glob('match-*.json')):
                g=load_match(p);rs=g['decisions']
                cs.update({'raw_'+k:v for k,v in crossing_stats(g).items()})
                times=Counter()
                for i,row in enumerate(rs):
                    s=row['state'];n=s['active']
                    if not n or s['mode']!='normal' or s['possession']!=[0,n]:continue
                    ready=s['ball'][0]>.46 and abs(s['ball'][1])*83.6>13
                    for label,val in [('wide',ready),('target',ready and cross_choices(s,rs[i-1]['state'] if i else None)),('supply',wide_outlet(s,rs[i-1]['state'] if i else None))]:
                        if val:
                            cs[label+'_ticks']+=1
                            if i-times.get(label,-100)>35:cs[label+'_entries']+=1
                            times[label]=i
        res[level]=cs;print(level,cs,flush=True)
    save(OUT/'archived-cross-supply.json',res)

if __name__=='__main__':run()
