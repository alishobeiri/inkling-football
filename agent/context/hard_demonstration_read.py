"""Estimate a reference player's preferred button from public hard-match state and recent play."""
import numpy as np
from math import dist

from action_availability import inactive_buttons
from demonstration_scout import weights
from mirrored_scout import REFLECT,REMAP
from passing_targets import held_key
from player_context import ACTION_KEYS,KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from spatial_scout import inputs,rank

SYSTEM=('You control @. Attack the right goal and defend the left. Compare your usual button with a second '
        'option learned from expert decisions in hard games. Read possession, the field position, and '
        'your current aim. Choose the button that helps score or prevents their goal. Movement and '
        'sprint stay held; a pass uses the aim at contact.'+MENU_SUFFIX)


def encode(state,history,prior,spatial):
    players,mask,field,base,flip=inputs(state,history[-4:],prior)
    full=rank(players,mask,field,base,spatial)
    # Track the closest shirts and their motion around the ball, retaining a missing-player mask.
    local=[]
    for team,eligible in zip(players,mask,strict=True):
        indices=np.argsort(np.where(eligible,team[:,8],np.inf))[:3]
        local.extend(np.where(eligible[indices,None],team[indices,:13],0).ravel())
    recent=np.zeros((4,20),dtype=np.float32)
    for i,row in enumerate(reversed(history[-4:])):
        if row['state']['score']!=state['score']:break
        k=row['reply'];k=REFLECT.get(k,k) if flip else k
        recent[i,ACTION_KEYS.index(k) if k in ACTION_KEYS else 19]=1
    return np.asarray([*field,*full,*local,*recent.ravel()],dtype=np.float32),full,flip


def predict(x,base,model):
    z=np.clip((x-model['mean'])/model['scale'],-7,7)
    for i in range(2):
        z=np.maximum(0,z@model[f'w{i}']+model[f'b{i}'])
    return base*model['prior_weight']+z@model['w2']+model['b2']


def logits(rows,tick,scout,spatial,model):
    s=rows[tick]['state']
    x,base,flipped=encode(s,rows[max(0,tick-4):tick],weights(scout['path'],scout['sha256']),
                          weights(spatial['path'],spatial['sha256']))
    values=predict(x,base,weights(model['path'],model['sha256']))
    return values[REMAP] if flipped else values


def briefing(game,tick,original):
    cfg=game['features']['hard_game_read'];rows=game['decisions'];s=rows[tick]['state']
    if original not in ACTION_KEYS or tick%cfg['interval'] or s['mode']!='normal':
        return
    if any(r.get('hard_game_read') for r in rows[max(0,tick-cfg['cooldown']):tick]):
        return
    pass_review = cfg.get('own_half_pass_review')
    if pass_review and (s['ball'][0] >= 0 or s['active'] == 0 or s['possession'] != [0, s['active']] or not held_key(s)):
        return
    values=logits(rows,tick,game['features']['demonstration_scout'],cfg['spatial'],cfg)
    a,b=np.argsort(-values)[:2]
    wanted=ACTION_KEYS[a]
    if wanted==original or values[a]-values[b]<cfg['margin'] or wanted in inactive_buttons(s):
        return
    n=s['active'];side,owner=s['possession']
    ball=metres(s['ball']);me=metres(s['ours'][n]);their_goal=dist(ball,(54.4,0));our_goal=dist(ball,(-54.4,0))
    if side==0 and owner==n:
        room=min(dist(me,metres(p)) for j,p in enumerate(s['theirs']) if s['theirs_active'][j])
        desc=f'@ #{n} has the ball {their_goal:.0f} m from their goal. Nearest opponent {room:.0f} m.'
    elif side==1:
        cover='goal-side' if me[0]<=ball[0] else 'behind the play'
        desc=f'Their #{owner} carries {our_goal:.0f} m from our goal. @ #{n} is {dist(me,ball):.0f} m from the ball, {cover}.'
    elif side==0:
        desc=f'Our #{owner} has the ball. @ #{n} is {dist(me,ball):.0f} m away.'
    else:
        closest=min((dist(metres(p),ball),j) for j,p in enumerate(s['theirs']) if s['theirs_active'][j])
        desc=f'Loose ball. @ #{n} is {dist(me,ball):.0f} m away; their #{closest[1]} is {closest[0]:.0f} m away.'
    aim=held_key(s)
    head='no direction held' if not aim else 'aimed '+KEY_TO_ACTION[aim].replace('_',' ')
    ordered=[original,wanted] if (tick+n)%2 else [wanted,original]
    choice=' | '.join(f"{k}={KEY_TO_ACTION[k].replace('_',' ')} ({'usual choice' if k==original else 'hard-game estimate'})" for k in ordered)
    text = f"{desc} @ is {head}, sprint {'on' if 'sprint' in s['sticky'] else 'off'}. {choice}"
    tag = dict(original=original, alternative=wanted, options=ordered, margin=round(float(values[a]-values[b]),3))
    if pass_review:
        from hard_pass_context import show_outcomes
        text, facts = show_outcomes(text, rows, tick, tag, pass_review)
        if not facts:
            return
        tag['pass_situation'] = 'pending' if 'pending' in facts else 'fresh'
        if security:=cfg.get('settled_outlet_risk'):
            from outlet_security import compare_options
            balanced=compare_options(text,s,tag,security)
            if balanced is None:
                return
            text=balanced
            tag['shared_outlet_risk']=True
    return text, tag


def reconsider(game,tick,original,choose):
    from outlet_pass_intent import pair
    if item:=briefing(game,tick,original):
        text,tag=item
        game['decisions'][tick]['hard_game_read']=tag
        return choose(pair(game['features']['hard_game_read']['system'],text))
    return original


def messages(game,tick):
    from outlet_pass_intent import pair
    saved=game['decisions'][tick]['hard_game_read']
    text,tag=briefing(game,tick,saved['original']);assert tag==saved
    return pair(game['features']['hard_game_read']['system'],text)
