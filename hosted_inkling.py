"""Use Tinker's native sampler for single-token football actions on the free model."""

import json
from math import isfinite
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

ROOT = Path(__file__).resolve().parent
from player_context import KEY_TO_ACTION
from sampling_protocol import BALANCED_SUFFIX, DELIBERATION, MENU_SUFFIX, displayed_keys, menu_orders
from phase_controls import prompt_keys

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


class HostedInkling:
    def __init__(self, checkpoint=None):
        load_dotenv(ROOT / ".env")
        self.renderer = renderers.Inkling2(effort=0.0)
        self.deliberative = renderers.Inkling2(effort=.18)
        self.tokenizer = self.renderer.tokenizer
        self.service = tinker.ServiceClient()
        self.model = checkpoint or MODEL
        source = {"model_path":checkpoint} if checkpoint else {"base_model":MODEL}
        self.sampler = self.service.create_sampling_client(**source).result()
        self.params = tinker.types.SamplingParams(max_tokens=1, temperature=0.0)

    def sample_keys(self, messages, count, temperature):
        """Return every draw for a fixed immediate-action prompt, including invalid keys."""
        spans, _ = self.renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts(messages))
        tokens = token_spans_to_tinker_model_input(spans).to_ints()
        tokens.extend(self.tokenizer.encode_special(name) for name in ("message_model", "content_text"))
        params = tinker.types.SamplingParams(max_tokens=1, temperature=temperature)
        result = self.sampler.sample(tinker.ModelInput.from_ints(tokens), count, params).result()
        if len(result.sequences) != count:
            raise ValueError("Hosted sampler returned an incomplete group")
        return [self.tokenizer.decode(seq.tokens) if len(seq.tokens)==1 else None for seq in result.sequences]

    def choose_across_orders(self, messages):
        started=time.monotonic()
        system=messages[0]["content"].removesuffix(BALANCED_SUFFIX)
        controls=prompt_keys(system)
        observation=messages[-1]["content"]
        menu=displayed_keys(observation,controls)
        tokens={key:self.tokenizer.encode_ordinary(key) for key in menu}
        if any(len(ids)!=1 for ids in tokens.values()):
            raise ValueError("Each displayed action must map to one token")
        header=[self.tokenizer.encode_special(n) for n in ("message_model","content_text")]
        orders=menu_orders(observation,controls)
        scores={k:[] for k in sorted(menu)}
        for order in orders:
            request=[dict(messages[0],content=system),*messages[1:-1],dict(messages[-1],content=order)]
            spans,_=self.renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts(request))
            prefix=token_spans_to_tinker_model_input(spans).to_ints()+header
            jobs={k:self.sampler.compute_logprobs(tinker.ModelInput.from_ints(prefix+tokens[k]),
                                                  prompt_logprobs_last_n=1) for k in scores}
            for k,job in jobs.items():
                probability=job.result()[-1]
                if probability is None or not isfinite(probability):
                    raise ValueError("Expected a finite next-button log probability")
                scores[k].append(probability)
        means={k:sum(s)/len(s) for k,s in scores.items()}
        chosen=max(means,key=means.get)
        return dict(key=chosen,action=menu[chosen],model=self.model,restricted=True,
                    ordered_logprobs=scores,mean_logprobs=means,seconds=round(time.monotonic()-started,2))

    def choose(self, messages):
        started = time.monotonic()
        system = messages[0]["content"]
        if system.endswith(BALANCED_SUFFIX):
            return self.choose_across_orders(messages)
        menu_only = system.endswith(MENU_SUFFIX)
        if menu_only:
            messages = [dict(messages[0], content=system.removesuffix(MENU_SUFFIX)), *messages[1:]]
        legal_keys = prompt_keys(messages[0]["content"])
        if menu_only:
            legal_keys = displayed_keys(messages[-1]["content"],legal_keys)
        deliberate = messages[0]["content"].endswith(DELIBERATION)
        renderer = self.deliberative if deliberate else self.renderer
        spans, _ = renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts(messages))
        tokens = token_spans_to_tinker_model_input(spans).to_ints()
        model_header, text_header, end = (self.tokenizer.encode_special(name) for name in
                                           ("message_model", "content_text", "end_message"))
        count = 0
        if deliberate:
            params = tinker.types.SamplingParams(max_tokens=160, temperature=0, stop=renderer.stop())
            thought = self.sampler.sample(tinker.ModelInput.from_ints(tokens), 1, params).result()
            generated = thought.sequences[0].tokens
            count = len(generated)
            if text_header in generated:
                header_index = generated.index(text_header)
                tokens.extend(generated[:header_index + 1])
            else:
                # Match the native boundary if the model still has a reasoning
                # message open at its limit. Never write its private text to disk.
                if generated and generated[-1] == model_header:
                    generated = generated[:-1]
                tokens.extend(generated)
                if tokens[-1] != end:
                    tokens.append(end)
                tokens.extend((model_header, text_header))
        else:
            tokens.extend((model_header, text_header))
        prompt = tinker.ModelInput.from_ints(tokens)
        # Keep the SDK's pending sample alive through a reconnect. A wall-clock
        # timeout here discarded the handle and aborted otherwise resumable games.
        result = self.sampler.sample(prompt, 1, self.params).result()
        generated = result.sequences[0].tokens
        key = self.tokenizer.decode(generated)
        restricted = len(generated) != 1 or key not in legal_keys
        if restricted:
            scores = self.sampler.sample(prompt, 1, self.params, topk_sample_logprobs=32).result()
            legal = [(lp, self.tokenizer.decode([token])) for token, lp in scores.sequences[0].topk_logprobs[0]
                     if self.tokenizer.decode([token]) in legal_keys]
            if not legal and menu_only:
                # A listed key may have a low probability. Score every offered token
                # on the same prefix rather than substituting a locally chosen action.
                pending = {}
                for offered in legal_keys:
                    token = self.tokenizer.encode_ordinary(offered)
                    if len(token) != 1:
                        raise ValueError(f"Expected a one-token action: {offered!r}")
                    candidate = tinker.ModelInput.from_ints([*tokens,*token])
                    pending[offered] = self.sampler.compute_logprobs(candidate,prompt_logprobs_last_n=1)
                legal = [(job.result()[-1],offered) for offered,job in pending.items()]
            if not legal:
                raise RuntimeError(f"No legal action among top tokens after {key!r}")
            _, key = max(legal)
        result = dict(key=key, action=legal_keys[key], model=self.model, restricted=restricted,
                      seconds=round(time.monotonic() - started, 2))
        if deliberate:
            result["deliberation_sample_tokens"] = count
        return result


def main():
    clients = {}
    for line in sys.stdin:
        request = json.loads(line)
        checkpoint = request.get("checkpoint")
        if checkpoint not in clients:
            clients[checkpoint] = HostedInkling(checkpoint)
        result = clients[checkpoint].choose(request["messages"])
        print(json.dumps(dict(frame=request["frame"], prompt=request["prompt"], **result)), flush=True)


if __name__ == "__main__":
    main()
