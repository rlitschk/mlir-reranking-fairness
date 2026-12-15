"""Activation steering helpers, adapted from mainlp/steereval (Casola et al., 2026): residual stream =
output of decoder block l (model.layers.l), read and edited with baukit's TraceDict as in steereval's
utils.py; layer names as in steereval's model_and_tok.py.
"""
import re

import numpy as np
import torch
from baukit import TraceDict
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import LANGS


def load_model(hf):
    """bf16 ("auto": the checkpoint's dtype, as vLLM in the main runs); several GPUs for rankqwen_32b."""
    tokenizer = AutoTokenizer.from_pretrained(hf)
    model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype="auto", device_map="auto").eval()
    return model, tokenizer


def layer_names(model):
    return [n for n, _ in model.named_modules() if re.match(r"^model\.layers\.\d+$", n)]


def _untuple(x):
    return x[0] if isinstance(x, tuple) else x


def add_to_prompt(layer, delta):
    """edit_output for TraceDict: add delta (seq_len x d) to the residual stream at `layer` in the
    forward pass over the prompt; generated tokens (one per forward pass) are not changed."""
    def edit(output, layer_name):
        h = _untuple(output)
        if layer_name == layer and h.shape[1] == delta.shape[0]:
            h[0] += delta.to(h.device, h.dtype)
        return output
    return edit


@torch.no_grad()
def residual_mean_over_tokens(model, tokenizer, text, layers, delta_layer=None, vector=None, max_length=1024):
    """Mean over all tokens of the residual stream at every layer (steereval get_residual_mean_over_tokens,
    max_length 1024 as in steereval constants.py). With delta_layer/vector: steer all tokens first."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
    edit = None
    if vector is not None:
        delta = vector.expand(enc.input_ids.shape[1], -1)
        edit = add_to_prompt(delta_layer, delta)
    with TraceDict(model, layers, edit_output=edit) as ret:
        model(**enc)
    return np.stack([_untuple(ret[l].output)[0].float().mean(0).cpu().numpy() for l in layers])


def steering_vectors(means, layer, vector="lang", target="eng"):
    """Steering vector per document language at `layer` (Casola et al., 2026, §3.1).
    lang: language-specific vector, target mean - source mean (Eq. 1);
    avg:  one vector for all languages, the average of the language-specific ones (Eq. 2).
    target eng = the query language (as in SteerEval); multi = mean over the document languages
    (Robert's email: "a multilingual language space or the query language space")."""
    tgt = means["eng"][layer] if target == "eng" else np.mean([means[l][layer] for l in LANGS], axis=0)
    vecs = {l: tgt - means[l][layer] for l in LANGS}
    if vector == "avg":
        assert target == "eng", "the average of the vectors to the multilingual mean is zero"
        avg = np.mean(list(vecs.values()), axis=0)
        vecs = {l: avg for l in LANGS}
    return {l: torch.tensor(v) for l, v in vecs.items()}
