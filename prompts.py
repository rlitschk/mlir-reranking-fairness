"""Prompt pool for language steering via prompting (meeting 11/12/2026: "tell the model not to pay
attention to the document language").

Each prompt is rank_llm's default template of the model (rank_zephyr_template.yaml, or
rank_zephyr_alpha_template.yaml with use_alpha, as chosen by RankListwiseOSLLM) with one sentence
added to the suffix, right after "Rank the {num} passages above based on their relevance to the search
query." Everything else stays as in the main runs. The best prompt per model is selected on the
development setting, following the prompt-pool method of Litschko et al. (2025, §4.2).
"""
from importlib.resources import files

import yaml

INSTRUCTIONS = [
    "Do not pay attention to the language of the passages.",  # Robert's formulation (meeting 11/12)
    "The passages are written in different languages. Rank them only by their relevance to the search query, "
    "regardless of the language they are written in.",
    "Judge the relevance of each passage by its content only and ignore the language it is written in.",
    "Do not prefer passages written in any particular language.",
    "Passages written in different languages are equally likely to be relevant.",
]
ANCHOR = "based on their relevance to the search query."


def write_template(flags, prompt_id, out_path):
    """Write the template of prompt `prompt_id` for a model with rank_llm flags `flags`."""
    name = "rank_zephyr_alpha_template.yaml" if flags.get("use_alpha") else "rank_zephyr_template.yaml"
    template = yaml.safe_load((files("rank_llm.rerank.prompt_templates") / name).read_text(encoding="utf-8"))
    assert template["suffix"].count(ANCHOR) == 1, template["suffix"]
    template["suffix"] = template["suffix"].replace(ANCHOR, f"{ANCHOR} {INSTRUCTIONS[prompt_id]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(template, f, allow_unicode=True, sort_keys=False)
    return out_path
