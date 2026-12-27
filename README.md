# peft-bench: a controlled comparison of low-rank fine-tuning methods

## Abstract

Parameter-efficient fine-tuning (PEFT) adapts a pretrained language model by training a small number of additional parameters while the original weights stay fixed. Several low-rank methods exist, and the choice of method and rank is often made by convention. This repository provides a reproducible protocol for making that choice empirically. It compares LoRA, rsLoRA, LoRA+ and DoRA over a range of ranks, measures both task acquisition and the loss of prior ability, and confirms the selected model on held-out tests. Two controlled experiments on small models illustrate the protocol. The first studies forgetting and weight geometry: there, the new task was carried almost entirely by changes in the *direction* of weight vectors rather than their *magnitude*. The second validates the protocol on **spare parts logistics**, with six common optimisation decisions whose best answers can be calculated. The selected model reached decisions costing on average 0.9% more than the optimum on held-out cases, against 1.7% for gradient-boosted trees and 58% for simple rules; averaged over training runs, the trees were slightly more accurate but made costlier errors. The two experiments favour different ranks, which supports choosing the rank per task.

**Contents:** [Background](#1-background) · [Methods](#2-methods-compared) · [Direction and magnitude](#3-direction-and-magnitude) · [Protocol](#4-evaluation-protocol) · [Experiment 1](#5-experiment-1-forgetting-and-weight-geometry) · [Experiment 2: spare parts](#6-experiment-2-spare-parts-logistics) · [Applications](#7-applications) · [Limitations](#8-limitations) · [Reproduction](#9-reproduction) · [References](#references)

## 1. Background

Let $W_0 \in \mathbb{R}^{d_{out} \times d_{in}}$ be a pretrained weight matrix. Full fine-tuning updates all $d_{out} d_{in}$ entries. Low-Rank Adaptation (LoRA) [1] keeps $W_0$ frozen and learns an update of rank at most $r$:

```math
W' = W_0 + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d_{out} \times r},\quad A \in \mathbb{R}^{r \times d_{in}}
```

This needs only $r(d_{out} + d_{in})$ trainable parameters. $B$ is initialised to zero, so training starts from the pretrained model. Two questions follow, and this repository addresses both:

1. **How large should the rank be?** A higher rank can express more, but also gives more room to overwrite existing behaviour.
2. **How should the update be scaled, optimised or parametrised?** The variants below differ on exactly these points.

Biderman et al. [6] report that LoRA learns less than full fine-tuning in standard settings, but better preserves performance outside the target domain. Any comparison therefore has to measure learning and forgetting together.

## 2. Methods compared

![Structure of the four methods](docs/methods.png)

*Figure 1. The four parametrisations. Grey is frozen; orange and blue are trained.*

| Method | Update | Difference from LoRA | Motivation given by its authors |
| --- | --- | --- | --- |
| **LoRA** [1] | $W_0 + \frac{\alpha}{r}BA$ | Reference method | Far fewer trainable parameters |
| **rsLoRA** [2] | $W_0 + \frac{\alpha}{\sqrt{r}}BA$ | Scaling factor | Dividing by $r$ slows learning at higher ranks |
| **LoRA+** [3] | As LoRA, with $\eta_B = \lambda \eta_A$ | Optimiser | Equal learning rates are inefficient for wide models |
| **DoRA** [4] | $m \odot \dfrac{W_0 + \frac{\alpha}{r}BA}{\lVert W_0 + \frac{\alpha}{r}BA \rVert}$ | Parametrisation | Learns magnitude and direction separately |

QLoRA [5] is complementary: it stores the frozen base model in 4-bit precision, and is available here for each method through the `four_bit` setting.

**Settings used in both experiments.** LoRA, LoRA+ and DoRA use $\alpha = 2r$, which holds the scaling at 2 for every rank. rsLoRA uses a fixed $\alpha = 8$. LoRA+ uses $\lambda = 16$. Dropout is 0.05, and adapters are attached to all linear layers except the output layer.

## 3. Direction and magnitude

Each row $w$ of a weight matrix feeds one output unit, which computes $w \cdot x = \lVert w \rVert \lVert x \rVert \cos\theta$, where $\theta$ is the angle between $w$ and $x$. The row can be written as

```math
w = \underbrace{\lVert w \rVert}_{\text{magnitude}} \cdot \underbrace{\frac{w}{\lVert w \rVert}}_{\text{direction}}
```

The two parts have different roles:

- **Direction** determines *which* input pattern the unit responds to.
- **Magnitude** determines *how strongly* it responds.

![Geometry of direction and magnitude](docs/direction_magnitude.png)

*Figure 2. A weight vector can be rescaled, rotated, or both. The dashed arc marks constant magnitude.*

In LoRA, one product $BA$ changes both parts at once, so they cannot be adjusted independently. DoRA adds a trainable vector $m$ for the magnitudes and leaves $BA$ to act on the direction. The implementation used here, Hugging Face PEFT, normalises over the weights feeding each output unit, which are the rows in this notation.

`decompose.py` measures the two parts after training. For each row before ($w$) and after ($w'$) fine-tuning, it reports the rotation $\arccos\frac{w \cdot w'}{\lVert w \rVert \lVert w' \rVert}$ and the rescaling $\left|\frac{\lVert w' \rVert}{\lVert w \rVert} - 1\right|$. It then builds two counterfactual models, one with only the rotation applied and one with only the rescaling, and tests each.

## 4. Evaluation protocol

```mermaid
flowchart LR
    D[Training data] --> L[Remove near-copies<br/>of test questions]
    L --> T[Train every method<br/>at every rank]
    T --> C[Save several<br/>checkpoints per run]
    C --> S[Score on<br/>selection tests]
    S --> F{Retention<br/>at least 0.9?}
    F -- no --> X[Excluded]
    F -- yes --> P[Select best task score;<br/>ties go to lower rank]
    P --> H[Confirm once on<br/>held-out tests]
```

**Measures.** For a checkpoint $v$ and base model $b$, let $T(v)$ be the mean score on the new task and $G(v)$ the mean score on general questions. Retention is $\rho(v) = G(v) / G(b)$.

**Selection rule.** Among checkpoints with $\rho(v) \ge 0.9$, let $v^\ast$ have the highest $T$. A checkpoint is treated as tied with $v^\ast$ if its mean paired difference is within one standard error. Of the tied checkpoints, the one with the lowest rank is selected, then the simplest method.

**Confirmation.** Part of the test set (30% by default) plays no role in selection. The selected checkpoint is compared with the base model on it once, with a 95% paired bootstrap interval.

**Scoring.** Answers are scored by required phrases or by a panel of language-model judges. Judges see a rubric and a reference answer, but not which checkpoint wrote the answer. Zheng et al. [7] found that strong judges can agree with people at rates similar to agreement between people, but also examined position, verbosity and self-enhancement biases. A sample of answers, including those the judges disagree on, is therefore exported for human grading.

## 5. Experiment 1: forgetting and weight geometry

### 5.1 Setup

The base model is a six-layer Llama-style transformer with 683,424 parameters, trained from scratch to continue a number sequence. This is the *general* ability. The *new task* is to recall which of four storage zones holds each of 40 items. Each configuration is trained for 700 steps with AdamW at a learning rate of $3 \times 10^{-3}$, using one random seed.

There are 56 test questions: 28 task and 11 general for selection, and 12 task and 5 general for confirmation. Task tests use wording that does not occur in training, although every item does. They therefore measure recall under rephrasing, not generalisation to new items.

### 5.2 Results

*Table 1. Final checkpoint of each configuration, on the selection tests. The base model scores 18% on the task.*

| Method | Rank | Task score (%) | Retention (%) | Meets $\rho \ge 0.9$ |
| --- | ---: | ---: | ---: | :---: |
| LoRA | 1 | 50 | 100 | yes |
| LoRA | 2 | 100 | 91 | yes |
| LoRA | 8 | 100 | 100 | yes |
| LoRA | 32 | 68 | 0 | no |
| rsLoRA | 2 | 100 | 73 | no |
| rsLoRA | 8 | 100 | 73 | no |
| rsLoRA | 32 | 100 | 0 | no |
| LoRA+ | 2 | 43 | 9 | no |
| LoRA+ | 8 | 43 | 9 | no |
| LoRA+ | 32 | 43 | 0 | no |
| DoRA | 2 | 100 | 100 | yes |
| DoRA | 8 | 100 | 64 | no |
| DoRA | 32 | 100 | 9 | no |

![Task score, retention and use of rank](docs/sweep.png)

*Figure 3. All 52 checkpoints. Left: task score. Centre: task score against retention. Right: rank available, and the number of directions that carry 90% of the squared change.*

- **Rank and forgetting.** By the end of training, every configuration at rank 32 had lost at least 90% of its general ability.
- **Effective rank.** At rank 32, only 5 to 10 directions per module carried 90% of the squared change (DoRA not measured), so much of the added capacity was unused.
- **Selection.** LoRA at ranks 2 and 8 and DoRA at rank 2 were statistically tied. The rule selected LoRA at rank 2 (step 525). On the held-out tests it scored 100% against 25% for the base model, a gain of 75 points (95% interval 50 to 100, $n = 12$).
- **LoRA+.** Training was unstable. The shared learning rate, multiplied by 16 for $B$, is probably too high. This is a result about the setting, not about the method.

### 5.3 Direction and magnitude

![Measured rotation, rescaling and counterfactual accuracy](docs/decomposition.png)

*Figure 4. (a) Median rotation and (b) median rescaling of weight rows at the final checkpoint. (c) Task accuracy over all 40 task questions when only one component is applied. The base model scores 20%. LoRA at rank 1 and LoRA+ are omitted and appear in the data file.*

- **Direction carried the new task.** Applying only the rotation kept 83 to 100% task accuracy in every configuration that had fully learned the task.
- **Magnitude alone taught nothing.** Applying only the rescaling never raised accuracy above the base model's 20%.
- **DoRA kept rescaling small and stable,** at about 13 to 14% for every rank. Under LoRA it grew from 5% at rank 2 to 76% at rank 32.
- **Forgetting accompanied rotation.** At rank 32, rotation alone was enough to reproduce most of the forgetting, for DoRA as well. Controlling magnitude did not prevent it.

These observations are exploratory: they were made after selection and use all test questions.

### 5.4 Interaction between layers

![Development of the update during training](docs/network.gif)

*Figure 5. LoRA at rank 2, then rank 32, during training. Node size shows the norm of a module's update. Edge height shows $\lVert \Delta_j \Delta_i \rVert_F$, the strength with which the update to module $i$ feeds the update to a later module $j$. An interactive version is in `docs/network.html`.*

## 6. Experiment 2: spare parts logistics

### 6.1 Why this domain

Spare parts combine low, irregular demand with expensive downtime, so small decisions carry large costs. The field also has established models [9], which means the best decision can be calculated and a model's answers can be judged by what they would *cost*, not only by whether they match.

### 6.2 Six optimisation decisions

*Table 2. Each case is a short record of numbers, and the model answers with one option.*

| Decision | Question | Options | Basis for the best answer |
| --- | --- | --- | --- |
| Demand class | How does demand behave? | smooth, erratic, intermittent, lumpy | Demand interval above 1.32, squared variation above 0.49 [8] |
| Stock level | How many to keep at one site? | 0 to 6 | Poisson demand, one-for-one replenishment: holding against shortage cost |
| Stock location | Central, regional or close to customers? | 1, 4 or 16 sites | Savings from pooling stock against downtime while the part travels |
| Emergency sourcing | The shelf is empty. What now? | wait, lateral, emergency | Downtime and freight, plus the neighbour's own risk of running out |
| Repair or replace | Repair the failed part or buy? | repair, replace | Repair cost and success rate, plus spares tied up on each route |
| Last-time buy | How much to order before production ends? [10] | 60 to 150% of expected demand | Newsvendor: leftover against missing parts |

For the stock level, with monthly demand $\lambda$, lead time $L$, holding cost $h$, shortage cost $p$ and pipeline $X \sim \text{Poisson}(\lambda L)$, the chosen level minimises

```math
C(S) = h \mathbb{E}\left[(S - X)^+\right] + p \lambda P(X \ge S)
```

For the last-time buy, with total remaining demand $D$, unit price $c$ and extra cost $p$ per missing part, the order quantity minimises

```math
C(Q) = c \mathbb{E}\left[(Q - D)^+\right] + p \mathbb{E}\left[(D - Q)^+\right]
```

All cost models are in `spare_parts/scenarios.py`. Unit tests check both formulas against simulation.

### 6.3 Setup

- **Base model.** Four-layer transformer, 876,672 parameters, trained from scratch to compare numbers. It scores 100% on unseen comparisons, which serve as the general ability. It has seen spare parts records only with random answers.
- **Data.** 2,031 spare parts cases and 200 comparisons for training; 699 spare parts cases and 300 comparisons for testing. **No test case occurs in training**, so the test measures generalisation to new combinations of values.
- **Runs.** Four methods, ranks 2, 8 and 32, three random seeds each: 36 runs of 1,260 steps.
- **Learning rates.** Chosen separately for each method at rank 8, on held-back training records: 0.001 for LoRA and rsLoRA, 0.0001 for LoRA+ and 0.003 for DoRA.
- **Baselines.** Training all weights; gradient-boosted trees, one per decision, on the raw numbers; and simple rules, such as "expected demand plus one" or "repair below half the price".

*Excess cost* is the total cost of the chosen options divided by the total cost of the best options, minus one. It is calculated per decision and averaged over the five decisions that have a cost.

### 6.4 Results

*Table 3. All 699 test cases, final checkpoint, mean ± standard deviation over three seeds. Accuracy is averaged over the six decisions.*

| Method | Rank | Accuracy (%) | Excess cost (%) | Retention (%) |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 2 | 66.2 ± 2.1 | 10.3 ± 3.2 | 99.2 ± 0.2 |
| LoRA | 8 | 76.3 ± 2.4 | 2.7 ± 0.7 | 97.9 ± 0.2 |
| LoRA | 32 | 82.3 ± 4.7 | 1.8 ± 0.8 | 96.4 ± 0.8 |
| rsLoRA | 2 | 69.4 ± 2.5 | 6.8 ± 4.3 | 99.0 ± 0.3 |
| rsLoRA | 8 | 81.0 ± 4.6 | 1.7 ± 0.5 | 97.2 ± 1.9 |
| rsLoRA | 32 | 84.2 ± 0.4 | 1.5 ± 0.2 | 97.7 ± 0.7 |
| LoRA+ | 2 | 62.1 ± 2.0 | 17.3 ± 3.1 | 99.2 ± 0.2 |
| LoRA+ | 8 | 75.4 ± 2.1 | 2.9 ± 0.1 | 99.3 ± 0.6 |
| LoRA+ | 32 | 82.7 ± 0.6 | 1.9 ± 0.3 | 96.8 ± 1.5 |
| DoRA | 2 | 73.4 ± 2.2 | 3.6 ± 1.6 | 97.9 ± 0.8 |
| DoRA | 8 | 78.2 ± 2.8 | 2.4 ± 0.3 | 97.4 ± 1.5 |
| DoRA | 32 | 77.1 ± 0.8 | 2.3 ± 0.8 | 91.5 ± 1.6 |
| All weights | – | 88.7 ± 0.3 | 1.3 ± 0.1 | 95.1 ± 0.5 |
| Boosted trees | – | 85.4 ± 0.7 | 2.6 ± 0.1 | – |
| Simple rules | – | 46.9 | 59.2 | – |
| Most common answer | – | 38.7 | 58.3 | – |
| Base model | – | 23.8 | 245.2 | 100.0 |

![Accuracy, excess cost and retention by method and rank](docs/spare_parts_methods.png)

*Figure 6. Bars show the mean and dots the single runs.*

- **Higher rank helped here.** Accuracy rose with rank for LoRA, rsLoRA and LoRA+, and excess cost fell for every method. This is the opposite of Experiment 1, where rank 32 failed. The task is harder, the data set larger and the learning rates tuned, and this design cannot separate those causes.
- **Forgetting was mild.** All configurations met the retention limit on average. DoRA at rank 32 lost most, at 91.5%.
- **DoRA was strongest at rank 2,** with 73% accuracy against 62 to 69% for the others. At rank 32 it was weakest.
- **Low-rank training came close to full fine-tuning in cost** (1.5% against 1.3% excess), though not in accuracy (84% against 89%). The remaining errors were therefore mostly inexpensive ones.

**Selected model.** Four configurations were statistically tied, and the protocol selected rsLoRA at rank 8. On the 210 spare parts cases that played no part in selection:

![Selected model against baselines for each decision](docs/spare_parts_scenarios.png)

*Figure 7. Held-out cases for each decision. The demand class has only seven, so its result is indicative.*

- It answered 6.7 points more cases correctly than boosted trees (95% interval 1.0 to 11.9). Almost all of this came from the stock level, 89% against 53%. The trees were better at repair or replace.
- **This comparison favours the selected model,** which was the best of three runs. Averaged over runs (Table 3), boosted trees matched the optimum more often than every low-rank configuration, 85% against at most 84%, although the best of those had a lower excess cost, 1.5% against 2.6%.
- It did not differ measurably from full fine-tuning (2.4 points, 95% interval −2.4 to 7.1).
- Simple rules were adequate for repair or replace (2% excess cost) and poor for the stock level (191%) and last-time buy (55%).

### 6.5 What this means in practice

Where the cost model is known, as here, it should be solved directly: that is exact, fast and explainable. A fine-tuned model becomes useful when the inputs arrive as text, when one model must cover many decision types, or when expert decisions exist but the rule behind them was never written down. This experiment shows that low-rank fine-tuning can learn such decision rules from examples. It doesn't show that a language model should replace an optimiser.

## 7. Applications

The protocol suits tasks where a model must acquire specific behaviour, reference answers exist, and general ability must be kept. Spare parts logistics is studied in Section 6 at small scale. The others are candidates that have not been evaluated here.

| Field | Example task | Suitable measure |
| --- | --- | --- |
| Spare parts logistics | Stock level, location, sourcing, repair, last-time buy | Excess cost over the optimum |
| Customer service | Classify a message and choose the next step under a policy | Exact label |
| Information retrieval | Judge whether a document or product matches a query | Exact label |
| Law and compliance | Assign clauses to categories in a fixed scheme | Exact label, expert review |
| Healthcare administration | Structure free-text notes into defined fields | Field accuracy, clinical review |
| Education | Give feedback on answers against a marking scheme | Rubric, teacher agreement |
| Software engineering | Follow the conventions of a specific codebase | Automated tests |
| Low-resource languages | Adapt a multilingual model to one language or dialect | Rubric, native speakers |
| Research on PEFT | Study rank, scaling, forgetting and weight geometry | The measures in Sections 4 to 6 |

Fine-tuning is a poor fit where facts change often, where answers must be traceable to a source, or where explicit rules already solve the problem. A well-designed prompt should be included as a baseline before any fine-tuning result is reported.

## 8. Limitations

1. **Scale.** Both experiments use very small models trained from scratch. Neither the ranking of methods nor the error rates should be expected to transfer to full-size models.
2. **Synthetic data.** All spare parts cases, prices and costs are invented, and values come from fixed grids. The cost models are simplified: they treat one part at a time and leave out budgets, multi-level interactions, minimum order quantities and changing demand. No operational data has been used.
3. **Seeds.** Experiment 1 uses one seed. Experiment 2 uses three, which gives only a rough estimate of variation.
4. **Learning rates.** Experiment 1 uses one rate for all methods, which disadvantages LoRA+. Experiment 2 tunes the rate per method, but only at rank 8.
5. **Different scaling.** rsLoRA's scaling is 5.7, 2.8 and 1.4 at ranks 2, 8 and 32, against 2 for LoRA. Differences between them reflect scaling strength as well as its dependence on rank.
6. **Baselines.** The boosted trees use default settings, and the simple rules were not tuned.
7. **Untested paths.** The code has not yet been run on a full-size model, on a GPU, in 4-bit mode or with live language-model judges.
8. **Duplicate detection** finds near-copies, not questions that have been fully reworded.

## 9. Reproduction

Both experiments run on a CPU. On two cores, Experiment 1 took about eight minutes and Experiment 2 about two and a half hours.

```bash
pip install -r requirements.txt
python demo.py            # trains and evaluates all configurations (Section 5.2)
python decompose.py       # direction and magnitude analysis (Section 5.3)
python figures.py         # Figures 1, 2 and 4

python spare_parts/experiment.py prepare   # Experiment 2: data and base model
python spare_parts/experiment.py rates     # learning rate for each method
python spare_parts/experiment.py run       # 36 runs, scoring and selection
python spare_parts/full.py                 # reference: all weights trained
python spare_parts/analyse.py              # costs, baselines, Table 3, Figures 6 and 7

python -m pytest          # unit tests
```

To study another model, supply `train.jsonl` and `tests.jsonl` and set the methods and ranks in `config.yaml`:

```bash
python tune.py config.yaml --dry-run      # validates the data and reports the workload
python tune.py config.yaml
```

4-bit training also needs `bitsandbytes` and an NVIDIA GPU.

| File | Purpose |
| --- | --- |
| `tune.py` | Full protocol: training, scoring, selection, confirmation |
| `train_lora.py` | One training run |
| `decompose.py` | Direction and magnitude analysis |
| `track_versions.py` | Development of a single run |
| `neural_view.py` | Interaction between layer updates |
| `compare_weights.py` | Weight comparison of two complete models |
| `spare_parts/scenarios.py` | Six spare parts decisions, their cost models and simple rules |
| `spare_parts/experiment.py`, `full.py`, `analyse.py` | Experiment 2 |
| `examples/prepare.py` | Task data: order routing (synthetic), service dialogues ([ABCD](https://github.com/asappresearch/abcd), MIT), search relevance ([WANDS](https://github.com/wayfair/WANDS), MIT) |
| `examples/messages.py` | Message classification with a separate, explicit policy |
| `docs/*.csv` | Complete results of both experiments |

## References

1. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. D. Kalajdzievski. *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA.* 2023. [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)
3. S. Hayou, N. Ghosh, B. Yu. *LoRA+: Efficient Low Rank Adaptation of Large Models.* 2024. [arXiv:2402.12354](https://arxiv.org/abs/2402.12354)
4. S.-Y. Liu, C.-Y. Wang, H. Yin, P. Molchanov, Y.-C. F. Wang, K.-T. Cheng, M.-H. Chen. *DoRA: Weight-Decomposed Low-Rank Adaptation.* ICML 2024. [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
5. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
6. D. Biderman, J. Portes, J. J. Gonzalez Ortiz, et al. *LoRA Learns Less and Forgets Less.* TMLR, 2024. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)
7. L. Zheng, W.-L. Chiang, Y. Sheng, et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 Datasets and Benchmarks Track. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
8. A. A. Syntetos, J. E. Boylan, J. D. Croston. *On the categorization of demand patterns.* Journal of the Operational Research Society 56(5), 495–503, 2005. [doi:10.1057/palgrave.jors.2601841](https://doi.org/10.1057/palgrave.jors.2601841)
9. G.-J. van Houtum, B. Kranenburg. *Spare Parts Inventory Control under System Availability Constraints.* Springer, 2015. [Publisher page](https://www.springer.com/us/book/9781489976086)
10. S. Behfard, M. C. van der Heijden, A. Al Hanbali, W. H. M. Zijm. *Last time buy and repair decisions for spare parts.* European Journal of Operational Research 244(2), 498–510, 2015. [Working paper](https://ris.utwente.nl/ws/files/47488863/wp_429.pdf)

## Acknowledgements and licence

The code, experiments and text were prepared with the assistance of Claude, an AI model by Anthropic. This is an independent project and has not been peer reviewed. Released under the MIT licence.
