"""Keep cached actions from different Inkling sampling protocols distinct."""
import json
import re
from match_store import digest

DELIBERATION = "Consider the timing and immediate consequence of each option before choosing one listed key."
IMMEDIATE = "Inkling2 effort=0 greedy max_tokens=1 legal-v1"
BOUNDED = "Inkling2 effort=0.18 greedy deliberation_limit=160 final_tokens=1 legal-v1"
MENU_SUFFIX = "\n[decoder: displayed action keys only, v1]"
BALANCED_SUFFIX = "\n[decoder: score displayed keys across positions, v1]"


def displayed_keys(observation, controls):
    """Return the native actions explicitly labeled in this observation."""
    labels = re.findall(r"(?:^|\s)([^\s=]+)=", observation)
    if not labels or len(set(labels)) != len(labels) or any(k not in controls for k in labels):
        raise ValueError("Expected distinct native action keys in the current observation")
    return {k:controls[k] for k in labels}


def menu_orders(observation, controls):
    """Present each displayed key once in each position, keeping its description intact."""
    keys = displayed_keys(observation,controls)
    first = next(iter(keys))
    start = observation.index(first+"=")
    prefix = observation[:start]
    choices = sorted(observation[start:].split(" | "))
    if len(choices)!=len(keys) or {x.split("=",1)[0] for x in choices}!=set(keys):
        raise ValueError("Expected action labels separated by vertical bars")
    return [prefix+" | ".join(choices[j:]+choices[:j]) for j in range(len(choices))]


def policy_id(model, system):
    if system.endswith(BALANCED_SUFFIX):
        return digest(json.dumps([model,"Inkling2 effort=0 mean single-token logprob across cyclic orders v1",system]))
    protocol = BOUNDED if system.removesuffix(MENU_SUFFIX).endswith(DELIBERATION) else IMMEDIATE
    if system.endswith(MENU_SUFFIX):
        protocol += " displayed-actions-v1"
    return digest(json.dumps([model, protocol, system]))


def defense_sampler(features, system, default):
    """Select the football-trained weights bound to this decision menu."""
    for menu in (features.get("first_defender_at_loss", {}),
                 features.get("lead_contact", {}).get("regain_match_read", {})):
        if menu.get("system") == system and menu.get("sampler"):
            return menu["sampler"]
    cfg = features.get("passing_target_comparison", {})
    for feature in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(feature+"_system") == system and cfg.get(feature):
            return cfg[feature].get("sampler", default)
    return default
