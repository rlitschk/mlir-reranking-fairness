"""Activation steering helpers, adapted from mainlp/steereval (Casola et al., 2026): residual stream =
output of decoder block l (model.layers.l), read and edited with baukit's TraceDict as in steereval's
utils.py; layer names as in steereval's model_and_tok.py.
"""
import re
from pathlib import Path

import numpy as np
import torch
from baukit import TraceDict
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import LANGS


def checkpoint_dir(hf):
    """The weights vLLM loads: with model.safetensors.index.json only the shards listed there. transformers would
    prefer model.safetensors, which castorini/first_qwen3_8b also contains with empty tensors, so we load from a
    copy of the snapshot (symlinks) without it."""
    path = Path(snapshot_download(hf))
    if not (path / "model.safetensors.index.json").exists() or not (path / "model.safetensors").exists():
        return path
    shards = path.parent / f"{path.name}_shards"
    shards.mkdir(exist_ok=True)
    for f in path.iterdir():
        if f.name != "model.safetensors" and not (shards / f.name).exists():
            (shards / f.name).symlink_to(f.resolve())
    return shards


def load_model(hf):
    """bf16 ("auto": the checkpoint's dtype, as vLLM in the main runs); several GPUs for rankqwen_32b."""
    tokenizer = AutoTokenizer.from_pretrained(hf)
    model = AutoModelForCausalLM.from_pretrained(checkpoint_dir(hf), torch_dtype="auto", device_map="auto").eval()
    return model, tokenizer


def layer_names(model):
    return [n for n, _ in model.named_modules() if re.match(r"^model\.layers\.\d+$", n)]


def _untuple(x):
    return x[0] if isinstance(x, tuple) else x


def add_to_prompt(layer, delta):
    """edit_output for TraceDict: add delta (seq_len x d, or batch x seq_len x d) to the residual stream at
    `layer` in the forward pass over the prompt; generated tokens (one per forward pass) are not changed."""
    def edit(output, layer_name):
        h = _untuple(output)
        if layer_name == layer and h.shape[1] == delta.shape[-2]:
            h += delta.to(h.device, h.dtype)
        return output
    return edit


def grid_layers(n_layers, layers=None, depths=None):
    """Layer indices to steer: explicit (negative = from the end), relative depths (0.5 = middle layer), or by
    default the last quarter of the layers (Casola et al., 2026, run scripts)."""
    if layers:
        return [l % n_layers for l in layers]
    if depths:
        return sorted({min(round(d * n_layers), n_layers - 1) for d in depths})
    return list(range(3 * n_layers // 4, n_layers))


def run_name(model, vector, target, layer, sigma):
    """<model>_hf: unsteered run with the Hugging Face backend; <model>_steer-...: one steering configuration."""
    return f"{model}_hf" if sigma == 0 else f"{model}_steer-{vector}-{target}_L{layer}_s{sigma:+g}"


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
