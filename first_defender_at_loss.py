"""Read the first defensive decision after an open-play loss in our half."""
from math import dist

from hard_defense_rl import LABELS, SYSTEM
from passing_targets import held_key
from shot_preparation import metres
from tactical_context import direction

def turnover(rows,t):
    if not t:return
    s=rows[t]['state']
    side,carrier=s['possession']
    if s['score'][1] or s['mode']!='normal' or side!=1 or carrier<=0 or s['ball'][0]>=0 or rows[t-1]['state']['possession'][0]==1:
        return
    # Bridge a loose pass or tackle only as far as the previous team's last possession.
    prev=t-1
    while prev>=max(0,t-40):
        old=rows[prev]['state']
        if old['score']!=s['score'] or old['mode']!='normal':return
        if old['possession'][0]>=0:break
        prev-=1
    if prev<max(0,t-40) or old['possession'][0]!=0 or old['ball'][0]>=0:return
    n=s['active']
    if n==0:return
    ball=metres(s['theirs'][carrier]);me=metres(s['ours'][n])
    candidates=[(dist(metres(p),ball),j) for j,(p,on) in enumerate(zip(s['ours'],s['ours_active'])) if j!=0 and j!=n and on]
    if not candidates:return
    gap,helper=min(candidates)
    return dict(prev=prev,shirt_lost=old['possession'][1],active=n,carrier=carrier,depth=round(ball[0]+54.4,1),
                width=round(abs(ball[1]),1),gap=round(dist(me,ball),1),ahead_of_ball=round(me[0]-ball[0],1),
                helper=helper,helper_gap=round(gap,1),same_shirt=old['possession'][1]==n)


def menus(rows, tick, original):
    info = turnover(rows,tick)
    if not info or info['width']>=19 or info['depth']>=36 or info['gap']>=5:
        return
    return current_menu(rows[tick]['state'], info, original)


def current_menu(s, info, original):
    if original not in LABELS:
        return
    n,carrier=info['active'],info['carrier']
    me=metres(s['ours'][n])
    ball=metres(s['theirs'][carrier])
    velocity=metres(s['theirs_direction'][carrier])
    touch=(ball[0]+3*velocity[0],ball[1]+3*velocity[1])
    goal=(-54.4,0.)
    length=max(.1,dist(touch,goal))
    block=tuple(p+min(3.8,length*.6)*(q-p)/length for p,q in zip(touch,goal))
    close,cover=direction(touch,me),direction(block,me)
    reasons={}
    for k,reason in ((close,"meet the carrier's next touch"),(cover,"get between the next touch and our goal")):
        reasons.setdefault(k,[]).append(reason)
    if info['gap']<2.5:
        reasons['t']=['attempt a sliding tackle']
    if info['helper_gap']+1<info['gap']:
        reasons['w']=['ask the game to switch outfield defender']
    keys=sorted({original,*reasons})
    if len(keys)<2:return
    mx=me[0]-ball[0];my=me[1]-ball[1]
    aim=LABELS.get(held_key(s),'none').replace('_',' ')
    intro=(f"Our goal left. Their #{carrier} is {info['depth']:.0f} m from our goal line and {ball[1]:+.0f} m laterally. "
           f"Carrier velocity ({velocity[0]:+.1f},{velocity[1]:+.1f}) m/tick. @ #{n} relative to him "
           f"({mx:+.0f},{my:+.0f}) m. Next defender #{info['helper']} is {info['helper_gap']:.1f} m from the carrier. "
           f"Heading {aim}, sprint {'on' if 'sprint' in s['sticky'] else 'off'}. ")
    plain=intro+' | '.join(f"{k}={LABELS[k].replace('_',' ')}" for k in keys)
    relation='goal-side' if mx<-.5 else 'behind the attack' if mx>.5 else 'level with the ball'
    source='You just lost it' if info['same_shirt'] else f"Our #{info['shirt_lost']} lost it"
    shaped=(f"{source}. @ #{n} is {info['gap']:.1f} m from their new carrier, {relation}. "
            f"The carrier is {info['depth']:.0f} m from our goal line. Our closest other outfielder is "
            f"{info['helper_gap']:.1f} m away. You are {dist(me,touch):.1f} m from their projected touch and "
            f"{dist(me,block):.1f} m from the goal-side blocking point. Heading {aim}. ")
    def label(k):
        description=LABELS[k].replace('_',' ')
        if k in reasons:
            description+=', '+' and '.join(reasons[k])
        return k+'='+description
    return plain,shaped+' | '.join(map(label,keys)),dict(original=original,options=keys,actor=n,
        carrier=carrier,press=close,cover=cover,behind=mx>.5)


def observation(game, tick, menu):
    plain, shaped, tag = menu
    wording = game["features"]["first_defender_at_loss"]["wording"]
    if wording == "distances":
        from turnover_running_start import observations
        model = game["features"]["defend_wide_delivery"]["approach_model"]
        return observations(game["decisions"][tick]["state"], plain, tag, model)[wording]
    return {"plain": plain, "shaped": shaped}[wording]


def reconsider(game, tick, original, choose):
    from outlet_pass_intent import pair
    cfg = game["features"]["first_defender_at_loss"]
    menu = menus(game["decisions"], tick, original)
    if menu is None:
        return original
    game["decisions"][tick]["first_defender_at_loss"] = menu[2]
    return choose(pair(cfg["system"], observation(game, tick, menu)))


def messages(game, tick):
    from outlet_pass_intent import pair
    cfg = game["features"]["first_defender_at_loss"]
    saved = game["decisions"][tick]["first_defender_at_loss"]
    menu = menus(game["decisions"], tick, saved["original"])
    assert menu[2] == saved
    return pair(cfg["system"], observation(game, tick, menu))


