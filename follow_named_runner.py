"""Retarget the original onside teammate when player movement changes who lies along a queued short pass."""
from math import dist,hypot
from moving_offside import projection
from onside_passing import margin,POWER
from passing_targets import held_key,receivers,receiver_on_heading
from sampling_protocol import MENU_SUFFIX
from tactical_context import KEYS,lane_gap,xy

SYSTEM=("You control @. A teammate can move out of the original passing angle before the foot contacts the ball. "
        "A different runner near the offside line may move into that angle. Keep track of the original "
        "onside teammate by shirt number. Choose one displayed button."+MENU_SUFFIX)
def read(rows,i):
    if i<2:return None
    s=rows[i]['state'];n=s['active'];head=held_key(s)
    if not n or not head or s['mode']!='normal' or s['possession']!=[0,n] or sum(s['theirs_active'])<2:return None
    j0=None
    for j in range(i-1,max(-1,i-15),-1):
        z=rows[j]['state']
        if z['possession']!=[0,n] or z['active']!=n or z['mode']!='normal' or z['score']!=s['score'] or held_key(z)!=head:break
        old=rows[j].get('reply')
        if old in ('h','l','s'):break
        if old=='p':j0=j
    if j0 is None or i-j0<2:return None
    z=rows[j0]['state'];initial=receivers(z,rows[j0-1]['state'] if j0 else None)
    who=receiver_on_heading(*initial,head,POWER['p'])[0]
    if not who or max(margin(z,who),projection(z,who,6))> -1:return None
    pitch=receivers(s,rows[i-1]['state']);now=receiver_on_heading(*pitch,head,POWER['p'])[0]
    if not now or now==who or max(margin(s,now),projection(s,now,4))<-.65:return None
    if max(margin(s,who),projection(s,who,5))>-.8:return None
    ops=[xy(p) for p,on in zip(s['theirs'],s['theirs_active']) if on]
    alt=[]
    for d in KEYS:
        if d==head:continue
        target,x,y=receiver_on_heading(*pitch,d,POWER['p'])
        if who!=target:continue
        distance=dist(pitch[:2],(x,y))*54.4
        lane=lane_gap(pitch[:2],(x,y),ops)*54.4
        room=min(dist((x,y),o) for o in ops)*54.4
        if 3<=distance<=32 and lane>=1.2 and room>=2:
            a=abs(KEYS.index(d)-KEYS.index(head));alt.append((min(a,8-a),d))
    if not alt:return None
    return dict(first=j0,head=head,who=who,intruder=now,other=min(alt)[1])
def line(f):
    return (f"Short pass already queued to #{f['who']}. #{f['intruder']} has moved into the original angle near the "
            f"offside line. #{f['who']} is still onside. {f['other']}=adjust aim toward #{f['who']} | "
            f"{f['head']}=keep aiming along the original angle")

def still_open(rows,i,r,origin):
    s=rows[i]['state']
    if s['possession']!=origin['possession'] or s['active']!=origin['active'] or s['mode']!='normal' or s['score']!=origin['score']:
        return False
    pitch=receivers(s,rows[i-1]['state'])
    return (max(margin(s,r['who']),projection(s,r['who'],3))<=-.5
            and receiver_on_heading(*pitch,r['other'],POWER['p'])[0]==r['who'])

def following_text(f,key,controls):
    return (f"Your short pass to #{f['who']} is still winding up. The runner is onside. "
            f"{f['other']}=hold the corrected aim toward #{f['who']} | {key}="+controls[key].replace('_',' '))

def offer(game,i,key):
    from phase_controls import keys_for,options
    rows=game['decisions']
    s=rows[i]['state']
    if not i or not s['active'] or s['mode']!='normal' or s['possession']!=[0,s['active']]:
        return None
    recent=None
    for j in range(i-1,max(-1,i-15),-1):
        r=rows[j];z=r['state']
        if z['score']!=s['score'] or z['active']!=s['active'] or z['mode']!='normal' or z['possession']!=s['possession']:break
        meta=r.get('runner_track')
        if meta and meta['stage']=='open':
            recent=(j,r,meta['window'])
            break
    if recent is not None:
        j,r,f=recent
        if i-j<=6 and r.get('reply')==f['other'] and all(still_open(rows,v,f,r['state']) for v in range(j+1,i+1)):
            if key in (f['other'],'5','r'):
                return None
            controls=keys_for(*options(game['features']))
            return following_text(f,key,controls),dict(stage='finish',start=j,original=key)
    if key not in ('1','2','3','4','5','6','7','8','9','r'):
        return None
    f=read(rows,i)
    if f is None or key not in (f['head'],'5','r') or (recent and recent[2]['first']==f['first']):
        return None
    return line(f),dict(stage='open',original=key,window=f)

def messages(game,i):
    m=game['decisions'][i].get('runner_track')
    if m is None:return None
    z=offer(game,i,m['original'])
    if z:
        return [dict(role='system',content=game['features']['follow_named_runner']['system']),dict(role='user',content=z[0])]

def decide(game,i,choose):
    from protect_lead_pass import decide as ordinary
    features=game['features'].copy();features.pop('follow_named_runner')
    first=ordinary(dict(game,features=features),i,choose)
    z=offer(game,i,first)
    if z is None:return first
    text,meta=z
    game['decisions'][i]['runner_track']=meta
    return choose([dict(role='system',content=game['features']['follow_named_runner']['system']),dict(role='user',content=text)])
