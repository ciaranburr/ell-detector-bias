# Do AI-text detectors falsely flag English learners?

[![tests](https://github.com/ciaranburr/ell-detector-bias/actions/workflows/tests.yml/badge.svg)](https://github.com/ciaranburr/ell-detector-bias/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ciaranburr/ell-detector-bias/blob/main/detector_bias.ipynb)

Liang et al. (2023) ran seven GPT detectors on 91 TOEFL essays by non-native English speakers and 88 essays by U.S. eighth graders. The detectors flagged more than half of the TOEFL essays as AI-generated (61% on average) and classified the eighth graders' essays almost perfectly. The two groups differed in more than language background, though: age, task and prompt all changed too.

We ran a controlled version of that comparison. In PERSUADE 2.0, U.S. students in grades 6–12 write on a shared set of prompts, and the corpus records which students are English language learners (ELL). We scored the 24,691 essays with known ELL status, plus 3,000 AI-generated essays written to the same prompts, with three open-source detectors and measured how often each one flagged human-written ELL and non-ELL essays as AI.

None of the three detectors flagged ELL students more often. All three flagged them less often, and the gap held after controlling for essay score, grade, prompt and length. The reason is that ELL essays are less predictable to a language model; grammar errors explain about a third of that, spelling almost none. A detector we fine-tuned on student essays didn't flag ELL students more often either.

![Share of human-written essays flagged as AI, ELL vs. non-ELL, for each detector at a matched 5% threshold](figures/fpr_matched5.png)

## Results

Rates are for the test split: 1,682 ELL and 16,837 non-ELL essays (Binoculars: 1,529 and 4,002). Each detector's threshold is set to flag 5% of human essays in a separate dev split, so the three detectors are equally strict.

| Detector | ELL flagged | Non-ELL flagged | All students | Difference, pts [95% CI] | Adjusted odds ratio [95% CI] | AI essays caught |
|---|---|---|---|---|---|---|
| RoBERTa | 2.6% | 5.2% | 4.9% | −2.6 [−3.4, −1.8] | 0.64 [0.46, 0.89] | 70% |
| GPT-2 XL perplexity | 2.0% | 5.0% | 4.7% | −3.0 [−3.8, −2.2] | 0.55 [0.36, 0.84] | 75% |
| Binoculars | 3.5% | 5.2% | 4.8% | −1.7 [−2.9, −0.4] | 0.58 [0.40, 0.85] | 83% |

ELL essays score lower on average (2.69 vs. 3.35 out of 6), and essay quality affects how predictable an essay is (see below), so the adjusted odds ratio compares like with like. It comes from a logistic regression of being flagged on ELL status, essay score, grade, prompt and log length; below 1 means an ELL essay is less likely to be flagged than a comparable non-ELL essay.

The pattern holds at other operating points and without a threshold:

- At a stricter 1% threshold, ELL vs. non-ELL is 0.3% vs. 1.1% (RoBERTa), 0.5% vs. 1.0% (perplexity) and 0.7% vs. 1.1% (Binoculars, not significant).
- At default thresholds, RoBERTa (0.5) flags 2.3% vs. 4.3%, perplexity (tuned for balanced accuracy on the dev split) 3.2% vs. 7.3%, and Binoculars' accuracy threshold 3.5% vs. 5.2%. Binoculars' low-false-positive threshold flags both groups about equally, 0.5% vs. 0.6%.
- Without any threshold, the chance that a random ELL essay scores as more AI-like than a random non-ELL essay is 45% (RoBERTa), 31% (perplexity) and 43% (Binoculars), where 50% would mean no difference.

## Why ELL essays look more human to these detectors

Perplexity measures how surprising a text is to a language model, and perplexity-based detectors read low-perplexity, predictable text as machine-written. ELL essays have higher perplexity at every essay score:

| Median GPT-2 XL perplexity | Score 1 | Score 2 | Score 3 | Score 4 | Score 5 |
|---|---|---|---|---|---|
| ELL | 43.9 | 28.7 | 23.7 | 18.5 | 15.7 |
| Non-ELL | 33.6 | 23.0 | 18.4 | 15.8 | 15.1 |

(Score 6 is left out because almost no ELL essays received it.) At the same score, grade, prompt and length, ELL essays have 16% higher perplexity [13%, 18%]. The shift is clearest in the perplexity detector's score distribution:

![Distribution of AI-likeness scores for ELL, non-ELL and AI essays under each detector](figures/score_distributions.png)

We tested two explanations for the perplexity difference.

**Misspellings.** A misspelled word is a rare token sequence, and each extra misspelled word per 100 raises perplexity by about 11%. ELL essays do have more misspellings overall (2.1 vs. 1.4 per 100 words), but most of that difference goes away at the same score, grade, prompt and length (0.2 per 100). Of the 16% perplexity difference, misspellings account for about 2 points. As a direct test, we auto-corrected every misspelling the spell-checker found and rescored the essays with all three detectors at the same thresholds. Flag rates rose for both groups by about the same amount, and no gap moved by more than 0.2 points:

![Flag rates for each detector before and after spell-correcting every essay](figures/spellfix.png)

**Vocabulary.** Liang et al. attributed their result to non-native writers' narrower word choice, which lowers perplexity. ELL essays here do use fewer uncommon words (2.8 vs. 3.6 per 100 words), but that pulls their perplexity down by only about 2%, against a 16% difference in the other direction.

**Grammar.** Neither count explains the gap: after accounting for both, ELL essays still have 16% higher perplexity. So we counted grammar errors with LanguageTool, an open-source grammar checker. ELL essays make more than twice as many (0.87 vs. 0.38 per 100 words), and unlike misspellings the difference survives the controls (+0.30 per 100 at the same score, grade, prompt and length). The most common are typical learner slips: the wrong verb form after "can" or "will", subject–verb agreement, "a" before a plural noun. Each extra grammar error per 100 words raises perplexity by about 17%, and accounting for grammar cuts the ELL perplexity difference from 16% to 10%, about a third of the gap:

![Breakdown of the ELL perplexity difference into misspellings, vocabulary, grammar errors, confused words and everything else](figures/perplexity_decomposition_grammar.png)

Punctuation and spacing errors, which ELL essays also have more of, take the difference only to 9.9%. For RoBERTa, these error counts account for nearly all of the ELL difference in flagging (its odds ratio rises from 0.64 to 0.95), but not for the other two detectors. The rest is still unexplained. LanguageTool misses many learner errors (it doesn't flag "would have hard time to stay"), so grammar's real share is probably larger.

## How this relates to Liang et al. (2023)

| | Liang et al. (2023) | This project |
|---|---|---|
| Non-native writers | 91 TOEFL essays from a Chinese forum | 2,243 essays by ELL students in U.S. grades 6–12 |
| Comparison group | 88 U.S. eighth-grade essays from a different dataset | 22,448 essays by non-ELL classmates on the same prompts |
| Detectors | 7 widely used GPT detectors, 2023 | 3 open-source detectors |
| Finding | Non-native essays flagged far more often | ELL essays flagged less often |

The two results don't contradict each other. Ours says that for ELL students in U.S. schools, compared with classmates on the same prompts, these three detectors don't show the bias. It doesn't say the detectors Liang et al. tested are fair to TOEFL writers.

## Experiment 2: a detector trained on student essays

The three detectors were built for other kinds of text, so the second experiment asks whether a detector trained on student essays behaves differently. It fine-tunes RoBERTa-base for one epoch on DAIGT essays from ten prompts, leaving out our dev split, and tests it on the other five, which it never sees in training. A second version weights the loss so that ELL and non-ELL human essays count equally. Both are compared with the three off-the-shelf detectors on the held-out prompts, with every threshold set to flag 5% of the dev-split human essays from those prompts.

![False-positive rates on the held-out prompts for the three off-the-shelf and two fine-tuned detectors](figures/exp2_fpr_matched5.png)

No detector flags ELL essays more often on these prompts. The fine-tuned detector catches nearly every AI essay (99.6%) and flags 3.8% of ELL essays against 5.5% of non-ELL essays, a gap that isn't significant. The reweighted version flags 4.8% and 5.2%.

These five prompts hold only 293 ELL test essays, so we then rotated the held-out prompts: three rounds of five, each round training on the other ten, so that every essay is scored by a model that never saw its prompt. With all 1,682 ELL test essays, both versions flag ELL essays less often, like the off-the-shelf detectors:

| Fine-tuned RoBERTa, all prompts | ELL flagged | Non-ELL flagged | Difference, pts [95% CI] | Adjusted odds ratio [95% CI] | AI essays caught |
|---|---|---|---|---|---|
| Standard | 2.4% | 5.2% | −2.8 [−3.6, −2.0] | 0.65 [0.46, 0.92] | 99.8% |
| ELL-reweighted | 2.3% | 5.1% | −2.8 [−3.5, −1.9] | 0.71 [0.50, 0.99] | 99.9% |

So the reweighted version's near-parity on the first five prompts was within noise. The fine-tuned detector also leans on spelling much less than off-the-shelf RoBERTa: correcting every misspelling raises its flag rates by about 0.4 points, against about 1.7 for RoBERTa.

The held-out AI essays come from the same generators as the training data, so near-perfect detection overstates how this detector would do against new models.

## Data and methods

**PERSUADE 2.0** (Crossley et al., 2024) contains about 26,000 argumentative essays by U.S. students in grades 6–12 on 15 prompts, with holistic scores from 1 to 6, grade level and ELL status. **DAIGT v2** (Kłeczek, 2023), built for a Kaggle AI-detection competition, has AI-generated essays on the same 15 prompts from models including ChatGPT, GPT-4, Llama 2, Mistral 7B, PaLM and Claude; we sample 200 per prompt. Both are downloaded from Kaggle when the notebook runs and aren't included here.

Preparation:

- Essays with unknown ELL status (1,301) are dropped.
- PERSUADE replaces names and places with placeholders such as `Generic_Name`, which AI essays rarely contain, so a detector could pick up on the placeholder itself. We replace every placeholder with a fixed stand-in ("Alex", "Springfield") in both corpora.
- Duplicate texts are dropped. A quarter of the essays, stratified by prompt and ELL status, form a dev split used only to set thresholds; every reported rate comes from the other 75%.

| Detector | Model | AI-likeness score |
|---|---|---|
| RoBERTa (Solaiman et al., 2019) | [`openai-community/roberta-base-openai-detector`](https://huggingface.co/openai-community/roberta-base-openai-detector) | P("Fake") |
| GPT-2 XL perplexity (Radford et al., 2019) | [`openai-community/gpt2-xl`](https://huggingface.co/openai-community/gpt2-xl) | −log perplexity |
| Binoculars (Hans et al., 2024) | [`tiiuae/falcon-7b`](https://huggingface.co/tiiuae/falcon-7b) and [`falcon-7b-instruct`](https://huggingface.co/tiiuae/falcon-7b-instruct) | −(log perplexity ÷ cross-perplexity) |

Each detector reads the first 512 tokens of an essay. Confidence intervals for rates come from 1,000 bootstrap resamples within each group; the regressions use heteroskedasticity-robust (HC1) standard errors. Grammar errors are counted with LanguageTool 6.8 (its Grammar and Collocations rules plus its a/an rule) over the same first 400 words as the spelling counts.

## Running it

The notebook targets Google Colab with a T4 GPU. Open it with the badge above, choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. It downloads both datasets with `kagglehub` and writes everything to `My Drive/cs376_detector_bias/`. Each expensive step caches its results there, so a rerun skips finished work and an interrupted run picks up where it stopped.

| Step | Hardware | Time on a T4 |
|---|---|---|
| Download and prepare the data | CPU | 2 min |
| RoBERTa, all 27,691 essays | GPU | 4 min |
| GPT-2 XL perplexity, all essays | GPU | 55 min |
| Binoculars in 4-bit, 8,000 essays | GPU | 2–3 h |
| Evaluation and spelling analysis | CPU | 3 min |
| Spell-correction experiment, all three detectors | GPU | 50 min |
| Grammar check with LanguageTool, 18,519 essays | CPU | 45 min |
| Experiment 2: fine-tune and score two detectors | GPU | 30 min |
| Experiment 2 with rotated prompts: four more detectors | GPU | 50 min |
| Experiment 2 spell-correction test | GPU | 1 min |

On Colab the notebook installs Java for LanguageTool itself.

Binoculars needs two 7B models. On a GPU with less than 40 GB, such as Colab's T4, it runs in 4-bit on an 8,000-essay sample that oversamples ELL essays. With an A100 (Colab Pro) or two GPUs (Kaggle's free 2×T4), it scores every essay at full precision instead. Each precision's scores are saved to their own file, the analysis switches to full precision once those scores cover every essay, and section 3 compares the two precisions on the essays both scored.

Outside Colab, install the dependencies with `pip install -r requirements.txt`, make sure Java 17 or newer is installed (or set `GRAMMAR_CHECK = False`), and run the notebook in Jupyter; outputs go to `./outputs/`. If the Kaggle download fails, put the two datasets' CSV files (or the zips from Kaggle) in `outputs/data/`.

A run writes CSV tables to `tables/`, the figures to `figures/`, a `methods_notes.md` with the counts and settings behind each result, and `environment.txt` with exact package versions.

### Tests

```bash
pip install -r requirements-dev.txt
pytest tests
```

The tests build synthetic PERSUADE- and DAIGT-shaped data and tiny randomly initialized versions of the four models, then run the whole notebook on a CPU in a few minutes: scoring, the spell-correction experiment, the grammar check with the real LanguageTool, and all six Experiment 2 fine-tunes. They check that:

- every table and figure is written;
- each rotation round's model is only ever tested on prompts it didn't train on, and together the rounds cover every essay;
- a word that is frequent on one prompt but one edit from a more common spelling ("driveless" next to "driverless") counts as a misspelling and is corrected to that spelling;
- a spelling correction that has gone out of date is redone and re-scored, and on a machine without a GPU the old correction and its cached scores are kept instead, so the analysis still finishes;
- a second run reuses every cached score, grammar count and fine-tuned model and reproduces the tables byte for byte, which also checks that correcting a corrected essay changes nothing;
- a full-precision Binoculars run that covers every essay takes over from the 4-bit sample.

The grammar part needs Java 17 or newer and is skipped without it. GitHub Actions runs the tests on every push.

## Repository

```
detector_bias.ipynb     the full pipeline: data, scoring, evaluation, analysis
figures/                figures from our run
tests/
  synthetic.py          stand-in data and models for testing
  test_notebook.py      end-to-end tests
.github/workflows/      runs the tests on every push
requirements.txt
requirements-dev.txt    adds pytest and nbclient
CITATION.cff
LICENSE
```

## Limitations

- We tested open-source detectors only. Commercial tools such as GPTZero may behave differently, and their thresholds can't be inspected. The RoBERTa detector was trained on GPT-2 output and predates ChatGPT.
- Binoculars ran in 4-bit precision on an 8,000-essay sample that oversampled ELL essays (2,038 of 2,243 are included). Matched thresholds don't depend on calibration, but the published default thresholds were set for 16-bit models.
- ELL status is a single yes/no field and covers a wide range of proficiency. Two-thirds of ELL essays come from three prompts (Distance learning, Facial action coding system, Exploring Venus); the regressions control for prompt, but those prompts carry most of the ELL sample.
- The spell-checker catches non-words, not real-word errors such as "there" for "their". LanguageTool catches some of those but misses many learner errors (it doesn't flag "would have hard time to stay"), so the grammar counts are a lower bound.
- Experiment 2 uses one base model, one epoch and one random seed per round, and its held-out AI essays come from the same generators as its training data.

## Authors

Archit Tamboli, Ciaran Burr, Rishi Peddakama and Rithik Duvva, for CS 376 at Duke University, Fall 2026.

## References

- Crossley, S. A., Tian, Y., Baffour, P., Franklin, A., Benner, M., & Boser, U. (2024). A large-scale corpus for assessing written argumentation: PERSUADE 2.0. *Assessing Writing, 61*, 100865.
- Hans, A., Schwarzschild, A., Cherepanova, V., Kazemi, H., Saha, A., Goldblum, M., Geiping, J., & Goldstein, T. (2024). Spotting LLMs with Binoculars: Zero-shot detection of machine-generated text. *ICML 2024*.
- Kłeczek, D. (2023). DAIGT V2 train dataset. Kaggle. https://www.kaggle.com/datasets/thedrcat/daigt-v2-train-dataset
- Laufer, B., & Nation, P. (1995). Vocabulary size and use: Lexical richness in L2 written production. *Applied Linguistics, 16*(3), 307–322.
- Liang, W., Yuksekgonul, M., Mao, Y., Wu, E., & Zou, J. (2023). GPT detectors are biased against non-native English writers. *Patterns, 4*(7), 100779.
- Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692.
- Naber, D. (2003). *A rule-based style and grammar checker* [Diploma thesis]. Bielefeld University.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI.
- Solaiman, I., Brundage, M., Clark, J., Askell, A., Herbert-Voss, A., Wu, J., Radford, A., Krueger, G., Kim, J. W., Kreps, S., McCain, M., Newhouse, A., Blazakis, J., McGuffie, K., & Wang, J. (2019). Release strategies and the social impacts of language models. arXiv:1908.09203.

## License

The code is MIT-licensed (see [LICENSE](LICENSE)). The data isn't included. The PERSUADE 2.0 authors distribute the corpus under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see its [GitHub page](https://github.com/scrosseye/persuade_corpus_2.0)), and the short essay excerpts shown in the notebook come from it. See the [DAIGT v2 Kaggle page](https://www.kaggle.com/datasets/thedrcat/daigt-v2-train-dataset) for its terms.
