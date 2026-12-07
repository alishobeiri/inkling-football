import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import tinker
from tml_renderers import chat,renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input
from hosted_inkling import HostedInkling
from match_store import load_match
from player_context import messages_at,KEY_TO_ACTION
from concurrent.futures import ThreadPoolExecutor
game=load_match(ROOT/'runs/reliability/v03/match-45.json')
client=HostedInkling()
def sample(pair):
    effort,index=pair
    renderer=renderers.Inkling2(effort=effort);tok=renderer.tokenizer
    msgs=messages_at(game,index)
    spans,parser=renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts(msgs))
    prompt=token_spans_to_tinker_model_input(spans)
    start=time.monotonic()
    res=client.sampler.sample(prompt,1,tinker.types.SamplingParams(temperature=0,max_tokens=216,stop=renderer.stop())).result(timeout=150)
    ids=res.sequences[0].tokens
    header=tok.encode_special('content_text')
    loc=[i for i,v in enumerate(ids) if v==header]
    key=tok.decode([ids[loc[-1]+1]]) if loc and loc[-1]+1<len(ids) else None
    # Retain only the final action and timing. No internal deliberation is logged.
    return dict(effort=effort,index=index,observation=msgs[-1]['content'],first_key=game['decisions'][index]['reply'],
                decision=key if key in KEY_TO_ACTION else None,tokens=len(ids),final_start=loc[-1] if loc else None,seconds=round(time.monotonic()-start,2))
with ThreadPoolExecutor(max_workers=4) as ex:
    for row in ex.map(sample,[(.18,497),(.18,633),(.40,497),(.40,633)]):print(json.dumps(row),flush=True)
