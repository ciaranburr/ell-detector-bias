"""Run the whole notebook end to end on synthetic data with tiny random models (CPU, several minutes).

The numbers it produces are meaningless. The tests check that every stage runs and writes its outputs, that the
spelling check handles topic words, that a second run reuses everything cached (scores, grammar counts, fine-tuned
models) and reproduces the same tables, and that a complete full-precision Binoculars run takes over from a sample.
The grammar analysis runs the real LanguageTool, which needs Java 17 or newer; without it that part is skipped.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from nbclient import NotebookClient

from synthetic import build_models, write_datasets

NOTEBOOK = Path(__file__).resolve().parents[1] / "detector_bias.ipynb"
TABLES = [
    "counts",
    "descriptives",
    "fpr",
    "auc",
    "regression",
    "tpr_by_source",
    "spelling",
    "spellfix",
    "exp2_fpr",
    "exp2_auc",
    "exp2_regression",
    "exp2_cv_fpr",
    "exp2_cv_auc",
    "exp2_cv_regression",
    "exp2_cv_rounds",
    "exp2_spellfix",
]
FIGURES = [
    "fpr_matched5",
    "fpr_default",
    "score_distributions",
    "perplexity_by_score",
    "perplexity_decomposition",
    "flags_by_misspelling",
    "spellfix",
    "exp2_fpr_matched5",
    "exp2_cv_fpr_matched5",
    "exp2_spellfix",
]
VARIANTS = ["standard", "ell_reweighted"]


def java_version() -> int:
    try:
        out = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr
    except FileNotFoundError:
        return 0
    m = re.search(r'version "(\d+)(?:\.(\d+))?', out)
    return 0 if m is None else int(m.group(2) or 0) if m.group(1) == "1" else int(m.group(1))


HAVE_JAVA = java_version() >= 17


def run_notebook(workdir: Path, parameters: dict) -> None:
    """Execute the notebook in workdir, overriding config values the way papermill does."""
    nb = nbformat.read(NOTEBOOK, as_version=4)
    index = next(i for i, cell in enumerate(nb.cells) if "parameters" in cell.metadata.get("tags", []))
    nb.cells.insert(index + 1, nbformat.v4.new_code_cell("\n".join(f"{k} = {v!r}" for k, v in parameters.items())))
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(workdir)}}).execute()


def snapshot(out: Path) -> dict[str, bytes]:
    """Every cached artifact and table, to compare across runs."""
    files = [*out.glob("scores_*.csv"), *out.glob("spellfix_scores_*.csv"), *out.glob("grammar_by_essay.csv")]
    files += [*out.glob("exp2_models/*/*.safetensors"), *(out / "tables").glob("*.csv")]
    return {str(p.relative_to(out)): p.read_bytes() for p in files}


def ids(path: Path) -> set[str]:
    return set(pd.read_csv(path, dtype={"id": str}).id)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    os.environ.update(HF_HUB_OFFLINE="1", MPLBACKEND="Agg")
    workdir = tmp_path_factory.mktemp("run")
    corpus = write_datasets(workdir / "outputs" / "data")  # the notebook writes to ./outputs outside Colab
    models = build_models(workdir / "models", corpus)
    parameters = {
        "ROBERTA_MODEL": models["roberta"],
        "PPL_MODEL": models["gpt2"],
        "BINO_OBSERVER": models["falcon-observer"],
        "BINO_PERFORMER": models["falcon-performer"],
        "BINO_MAX_ESSAYS": 600,  # a sample, as on a T4, so the Binoculars spell-correction sample differs
        "EXP2_BASE_MODEL": models["roberta"],
        "GRAMMAR_CHECK": HAVE_JAVA,
        "ALLOW_CPU_SCORING": True,
        "MIN_DEV_AUC": 0.0,  # random models can't tell AI from human
    }
    run_notebook(workdir, parameters)
    return workdir, parameters


def test_writes_every_table_and_figure(run):
    out = run[0] / "outputs"
    tables = TABLES + (["grammar"] if HAVE_JAVA else [])
    figures = FIGURES + (["perplexity_decomposition_grammar"] if HAVE_JAVA else [])
    missing = [f"tables/{t}.csv" for t in tables if not (out / "tables" / f"{t}.csv").exists()]
    missing += [f"figures/{f}.png" for f in figures if not (out / "figures" / f"{f}.png").exists()]
    missing += [f for f in ["methods_notes.md", "environment.txt"] if not (out / f).exists()]
    assert not missing


def test_scores_cover_their_essays(run):
    out = run[0] / "outputs"
    essays = pd.read_csv(out / "essays.csv", dtype={"id": str})
    for detector in ["roberta", "ppl"]:
        assert ids(out / f"scores_{detector}.csv") == set(essays.id), detector
    # Binoculars on a CPU runs in fp32, saved under its own name so it never mixes with 4-bit scores
    assert len(ids(out / "scores_binoculars_fp32.csv")) == 600
    assert not (out / "scores_binoculars.csv").exists()
    held = set(essays.loc[essays.heldout_prompt, "id"])
    for variant in VARIANTS:
        assert ids(out / f"scores_exp2_{variant}.csv") == held, variant
        rounds = [ids(out / f"scores_exp2_{variant}_fold{f}.csv") for f in (1, 2)]
        assert not (held & rounds[0]) and not (held & rounds[1]) and not (rounds[0] & rounds[1]), variant
        assert held | rounds[0] | rounds[1] == set(essays.id), variant


def test_rotation_never_tests_a_model_on_a_prompt_it_trained_on(run):
    out = run[0] / "outputs"
    essays = pd.read_csv(out / "essays.csv", dtype={"id": str})
    for fold, pool_file in [
        (0, "exp2_train_pool.csv"),
        (1, "exp2_train_pool_fold1.csv"),
        (2, "exp2_train_pool_fold2.csv"),
    ]:
        pool = pd.read_csv(out / pool_file)
        name = "scores_exp2_standard.csv" if fold == 0 else f"scores_exp2_standard_fold{fold}.csv"
        tested = set(essays.loc[essays.id.isin(ids(out / name)), "prompt"])
        assert tested and not tested & set(pool.prompt), pool_file


def test_false_positive_rates_cover_both_groups(run):
    out = run[0] / "outputs" / "tables"
    for name, detectors in [("fpr", 3), ("exp2_fpr", 5), ("exp2_cv_fpr", 5)]:
        fpr = pd.read_csv(out / f"{name}.csv")
        assert fpr.detector.nunique() == detectors, name
        rates = fpr.filter(like="fpr").select_dtypes("number")
        assert rates.notna().all().all() and ((rates >= 0) & (rates <= 1)).all().all(), name


def test_rotation_tests_every_essay(run):
    out = run[0] / "outputs"
    essays = pd.read_csv(out / "essays.csv", dtype={"id": str})
    test = essays[essays.split == "test"]
    fpr = pd.read_csv(out / "tables" / "exp2_cv_fpr.csv")
    for r in fpr[fpr.detector.str.startswith("Fine-tuned")].itertuples():
        assert r.n_ell == int((test.ell == 1).sum()) and r.n_ai == int((test.is_ai == 1).sum()), r.detector
    rounds = pd.read_csv(out / "tables" / "exp2_cv_rounds.csv")
    assert sorted(rounds["round"].unique()) == [0, 1, 2]


def test_spell_correction_covers_every_detector(run):
    tables = run[0] / "outputs" / "tables"
    spellfix = pd.read_csv(tables / "spellfix.csv")
    groups = spellfix[spellfix.row.isin(["ELL", "non-ELL"])].set_index(["detector", "row"]).essays
    assert groups.index.get_level_values(0).nunique() == 3
    assert groups["Binoculars"].sum() < groups["RoBERTa"].sum()  # only the essays Binoculars scored
    exp2 = pd.read_csv(tables / "exp2_spellfix.csv")
    assert exp2.detector.nunique() == 2
    assert exp2[exp2.row == "ELL"].essays.iloc[0] == groups["RoBERTa"]["ELL"]  # the same essays as RoBERTa's


def test_topic_word_near_misses_count_as_misspellings(run):
    out = run[0] / "outputs"
    spelling = pd.read_csv(out / "spelling_by_essay.csv", dtype={"id": str}, keep_default_na=False)
    misspelled = set(" ".join(spelling.misspelled_words).split())
    assert "driveless" in misspelled  # one edit from "driverless", which more essays use
    assert "driverless" not in misspelled  # a topic word, though not in the dictionary
    corrected = pd.read_csv(out / "spellfix_texts.csv", dtype={"id": str})
    with_typo = corrected[corrected.text.str.contains("driveless")]
    assert len(with_typo) and not with_typo.text_fixed.str.contains("driveless|priceless").any()


def test_outdated_corrections_are_scored_again(run, tmp_path):
    """A saved correction that correcting again would change (as after the topic-word fix) is redone and re-scored;
    the other cached scores stay as they were."""
    workdir, parameters = run
    shutil.copytree(workdir / "outputs", tmp_path / "outputs")
    out = tmp_path / "outputs"
    texts = pd.read_csv(out / "spellfix_texts.csv", dtype={"id": str})
    outdated = texts.id.iloc[0]
    texts.loc[texts.id == outdated, "text_fixed"] += " Becuase"  # a word the checker corrects
    texts.to_csv(out / "spellfix_texts.csv", index=False)
    scores_path = out / "spellfix_scores_roberta.csv"
    scores = pd.read_csv(scores_path, dtype={"id": str})
    scores.loc[scores.id == outdated, "score"] = -1.0
    scores.to_csv(scores_path, index=False)
    run_notebook(tmp_path, parameters)

    texts = pd.read_csv(out / "spellfix_texts.csv", dtype={"id": str}).set_index("id").text_fixed
    assert not texts[outdated].endswith("Becuase")
    rescored = pd.read_csv(scores_path, dtype={"id": str}).set_index("id").score
    assert rescored[outdated] != -1.0
    assert rescored.drop(outdated).equals(
        scores.set_index("id").score.drop(outdated).loc[rescored.drop(outdated).index]
    )


def test_finishes_without_a_gpu_when_work_is_left(run, tmp_path):
    """On a runtime without a GPU, an outdated correction (which would need re-scoring) is kept with its cached
    scores, so the spell-correction comparison still covers every detector and the rest of the notebook runs."""
    workdir, parameters = run
    shutil.copytree(workdir / "outputs", tmp_path / "outputs")
    out = tmp_path / "outputs"
    texts = pd.read_csv(out / "spellfix_texts.csv", dtype={"id": str})
    texts.loc[0, "text_fixed"] += " Becuase"
    texts.to_csv(out / "spellfix_texts.csv", index=False)
    (out / "tables" / "spellfix.csv").unlink()
    run_notebook(tmp_path, {**parameters, "ALLOW_CPU_SCORING": False})  # raises if any cell fails
    assert texts.id[0] in ids(out / "spellfix_scores_roberta.csv")  # kept until a GPU run redoes it
    assert pd.read_csv(out / "tables" / "spellfix.csv").detector.nunique() == 3


def test_rerun_reuses_everything_cached(run):
    workdir, parameters = run
    before = snapshot(workdir / "outputs")
    run_notebook(workdir, parameters)
    assert snapshot(workdir / "outputs") == before


def test_complete_full_precision_binoculars_takes_over(run, tmp_path):
    """A bf16 run covering every essay replaces the fp32 sample in every table, and the two are compared."""
    workdir, parameters = run
    shutil.copytree(workdir / "outputs", tmp_path / "outputs")
    out = tmp_path / "outputs"
    essays = pd.read_csv(out / "essays.csv", dtype={"id": str})
    sample = pd.read_csv(out / "scores_binoculars_fp32.csv", dtype={"id": str}).set_index("id").score
    rng = np.random.default_rng(0)
    full = pd.Series(rng.normal(sample.mean(), sample.std(), len(essays)), index=essays.id)
    full.loc[sample.index] = sample + rng.normal(0, 0.01 * sample.std(), len(sample))  # close to the sample
    full.rename_axis("id").rename("score").reset_index().to_csv(out / "scores_binoculars_bf16.csv", index=False)
    run_notebook(tmp_path, parameters)

    comparison = pd.read_csv(out / "tables" / "binoculars_precision.csv")
    assert set(comparison.detector) == {"Binoculars, bf16", "Binoculars, fp32"}
    test = essays[(essays.split == "test") & (essays.is_ai == 0)]
    binoculars = pd.read_csv(out / "tables" / "fpr.csv").query("detector == 'Binoculars'")
    assert (binoculars.n_ell + binoculars.n_non_ell == len(test)).all()  # every essay, not the 600-essay sample
    assert "bf16" in (out / "methods_notes.md").read_text()
