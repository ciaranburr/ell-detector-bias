"""Stand-ins for the Kaggle datasets and the Hugging Face models, small enough to run the notebook on a CPU.

The essays are random word salad and the models have random weights. The point is to exercise every code path
(cleaning, splitting, scoring, caching, evaluation, the spelling analysis), not to produce meaningful numbers.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

INDEPENDENT = [
    "Phones and driving",
    "Summer projects",
    "Community service",
    "Mandatory extracurricular activities",
    "Grades for extracurricular activities",
    "Cell phones at school",
    "Seeking multiple opinions",
    "Distance learning",
]
TEXT_DEPENDENT = [
    "Car-free cities",
    "Does the electoral college work?",
    "Exploring Venus",
    "The Face on Mars",
    "Facial action coding system",
    '"A Cowboy Who Rode the Waves"',
    "Driverless cars",
]
PROMPTS = INDEPENDENT + TEXT_DEPENDENT
TOPIC_PROMPT = "Driverless cars"  # over-represented, so it has enough strong essays to have topic words of its own

COMMON = """the a students school phone car people think because important should would could many time every day
venus mars face cowboy electoral college community service summer project learning distance opinion advice driving
cities technology emotion help believe however therefore also very good bad reason first second finally
conclusion example evidence author states argue claim""".split()
RARE = """ubiquitous meticulous paradigm juxtapose quintessential ephemeral nuanced eloquent salient pragmatic arduous
benevolent cacophony diligent egregious fastidious gregarious hapless idiosyncratic jubilant laconic magnanimous
nefarious obstinate pernicious quixotic sagacious taciturn vehement wistful zealous ambivalent cognizant dichotomy
esoteric frugal garrulous hegemony inexorable kinetic nostalgic ostensibly reticent superfluous tenacious venerable
whimsical austere""".split()
# "ceos" checks that corrections are stable: the dictionary has "ceo's", which reads as "ceo" + 's next time
MISSPELLED = "becuase alot dont thier enviroment diffrent beleive wich ceos".split()
PLACEHOLDERS = ["Generic_Name", "Generic_School", "PROPER_NAME", "LOCATION_NAME", "Generic_City"]


def word(rng: random.Random, ell: bool) -> str:
    """ELL essays misspell more often and never use the rare words."""
    r = rng.random()
    if r < (0.03 if ell else 0.015):
        return rng.choice(MISSPELLED)
    if not ell and r > 0.99:
        return rng.choice(RARE)
    return rng.choice(COMMON)


def essay(rng: random.Random, n_words: int, ell: bool, placeholders: bool = True) -> str:
    sentences, n = [], 0
    while n < n_words:
        words = [word(rng, ell) for _ in range(rng.randint(6, 16))]
        if placeholders and rng.random() < 0.15:
            words.insert(rng.randint(0, len(words)), rng.choice(PLACEHOLDERS))
        sentence = " ".join(words)
        sentences.append(sentence[0].upper() + sentence[1:] + ".")
        n += len(words)
    return "\n\n".join(" ".join(sentences[i : i + 5]) for i in range(0, len(sentences), 5))


def sprinkle(rng: random.Random, text: str, extra: list[str]) -> str:
    """Insert words at random places among the first 100, inside what the spelling counts read."""
    words = text.split(" ")
    for w in extra:
        words.insert(rng.randint(1, min(100, len(words) - 1)), w)
    return " ".join(words)


def write_datasets(data_dir: Path, n_human: int = 900, n_ai: int = 700, seed: int = 0) -> list[str]:
    """Write PERSUADE- and DAIGT-shaped CSVs into data_dir and return the human essay texts."""
    rng = random.Random(seed)
    persuade_rows, human = [], []
    for i in range(n_human):
        prompt = TOPIC_PROMPT if rng.random() < 0.08 else rng.choice(PROMPTS)
        r = rng.random()
        ell = "Yes" if r < 0.13 else "No" if r < 0.93 else rng.choice([np.nan, " "])  # some unknown status
        score = rng.randint(1, 6)
        text = essay(rng, rng.randint(120, 700), ell == "Yes")
        if prompt == TOPIC_PROMPT and score >= 4:
            # Strong essays use "driverless", which isn't in the dictionary; some misspell it "driveless", one edit
            # away. The topic-word check must keep the first and count the second as a misspelling.
            text = sprinkle(rng, text, ["driverless"] * 3 + (["driveless"] if rng.random() < 0.45 else []))
        human.append((f"E{i:05d}", text, prompt))
        meta = {
            "essay_id_comp": f"E{i:05d}",
            "full_text": text,
            "holistic_essay_score": score,
            "prompt_name": prompt,
            "task": "Independent" if prompt in INDEPENDENT else "Text dependent",
            "grade_level": rng.choice([6, 7, 8, 9, 10, 11, 12]) if rng.random() > 0.02 else np.nan,
            "ell_status": ell,
        }
        for j in range(rng.randint(2, 5)):  # the Kaggle copy has one row per discourse element
            persuade_rows.append({**meta, "discourse_id": f"E{i:05d}_{j}", "discourse_type": "Claim"})
    persuade_rows.append({**persuade_rows[0], "essay_id_comp": "E99999"})  # same text under a second id

    daigt_rows = []
    for _, text, prompt in human:
        if rng.random() < 0.7:  # DAIGT also contains PERSUADE essays, sometimes with whitespace changes
            text = text.replace("\n\n", "\n\n ") if rng.random() < 0.2 else text
            daigt_rows.append({"text": text, "label": 0, "prompt_name": prompt, "source": "persuade_corpus"})
    sources = ["chat_gpt_moth", "llama2_chat", "mistral7binstruct_v2", "falcon_180b_v1", "darragh_claude_v6"]
    for k in range(n_ai):
        prompt = PROMPTS[-1] if k < 6 else rng.choice(PROMPTS[:-1])  # one prompt gets very few AI essays
        text = essay(rng, rng.randint(150, 450), ell=False, placeholders=False)
        daigt_rows.append({"text": text, "label": 1, "prompt_name": prompt, "source": rng.choice(sources)})
    daigt_rows.append({**daigt_rows[-1], "source": "duplicate"})
    daigt_rows.append({"text": "An essay on another topic.", "label": 1, "prompt_name": "Other", "source": "x"})

    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(persuade_rows).to_csv(data_dir / "persuade_2.0_human_scores_demo_id_github.csv", index=False)
    pd.DataFrame(daigt_rows).sample(frac=1, random_state=seed).to_csv(data_dir / "train_v2_drcat_02.csv", index=False)
    return [text for _, text, _ in human]


def build_models(model_dir: Path, corpus: list[str]) -> dict[str, str]:
    """Save tiny randomly initialized versions of the four models, sharing a BPE tokenizer trained on corpus."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import (
        FalconConfig,
        FalconForCausalLM,
        GPT2Config,
        GPT2LMHeadModel,
        PreTrainedTokenizerFast,
        RobertaConfig,
        RobertaForSequenceClassification,
    )

    bpe = Tokenizer(models.BPE(unk_token="<unk>"))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    specials = ["<|endoftext|>", "<pad>", "<s>", "</s>", "<unk>", "<mask>"]
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    bpe.train_from_iterator(corpus, trainer)
    vocab = bpe.get_vocab_size()
    causal_tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe, eos_token="<|endoftext|>", bos_token="<|endoftext|>", unk_token="<unk>"
    )
    cls_tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        mask_token="<mask>",
    )

    paths = {name: str(model_dir / name) for name in ["roberta", "gpt2", "falcon-observer", "falcon-performer"]}
    torch.manual_seed(0)
    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=vocab, n_embd=32, n_layer=2, n_head=2, bos_token_id=0, eos_token_id=0))
    gpt2.save_pretrained(paths["gpt2"])
    causal_tok.save_pretrained(paths["gpt2"])
    for seed, name in enumerate(["falcon-observer", "falcon-performer"], start=1):
        torch.manual_seed(seed)
        config = FalconConfig(
            vocab_size=vocab,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            multi_query=True,
            parallel_attn=True,
            new_decoder_architecture=False,
            alibi=False,
            bias=False,
            bos_token_id=0,
            eos_token_id=0,
        )
        FalconForCausalLM(config).save_pretrained(paths[name])
        causal_tok.save_pretrained(paths[name])
    torch.manual_seed(3)
    config = RobertaConfig(
        vocab_size=vocab,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512 + cls_tok.pad_token_id + 2,
        pad_token_id=cls_tok.pad_token_id,
        num_labels=2,
        id2label={0: "Fake", 1: "Real"},  # same label names as the real detector
        label2id={"Fake": 0, "Real": 1},
    )
    RobertaForSequenceClassification(config).save_pretrained(paths["roberta"])
    cls_tok.save_pretrained(paths["roberta"])
    return paths
