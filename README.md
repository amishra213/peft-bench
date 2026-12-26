# peft-bench: a controlled comparison of low-rank fine-tuning methods

## Abstract

Parameter-efficient fine-tuning (PEFT) adapts a pretrained language model by training a small number of additional parameters while the original weights stay fixed. Several low-rank methods exist, and the choice of method and rank is often made by convention. This repository provides a reproducible protocol for making that choice empirically. It compares LoRA, rsLoRA, LoRA+ and DoRA over a range of ranks, measures both task acquisition and the loss of prior ability, and confirms the selected model on held-out tests. A controlled experiment on a small synthetic model illustrates the protocol. In that experiment, all four methods forgot severely at rank 32, and the new task was carried almost entirely by changes in the *direction* of weight vectors rather than their *magnitude*.

**Contents:** [Background](#1-background) · [Methods](#2-methods-compared) · [Direction and magnitude](#3-direction-and-magnitude) · [Protocol](#4-evaluation-protocol) · [Experiment](#5-experiment) · [Applications](#6-applications) · [Limitations](#7-limitations) · [Reproduction](#8-reproduction) · [References](#references)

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

**Settings used here.** LoRA, LoRA+ and DoRA use $\alpha = 2r$, which holds the scaling at 2 for every rank. rsLoRA uses a fixed $\alpha = 8$. LoRA+ uses $\lambda = 16$. Dropout is 0.05, and adapters are attached to all linear layers except the output layer.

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

## 5. Experiment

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

## 6. Applications

The protocol suits tasks where a model must acquire specific behaviour, reference answers exist, and general ability must be kept. The following are candidate applications; none has been evaluated here at full scale.

| Field | Example task | Suitable measure |
| --- | --- | --- |
| Customer service | Classify a message and choose the next step under a policy | Exact label |
| Information retrieval | Judge whether a document or product matches a query | Exact label |
| Law and compliance | Assign clauses to categories in a fixed scheme | Exact label, expert review |
| Healthcare administration | Structure free-text notes into defined fields | Field accuracy, clinical review |
| Education | Give feedback on answers against a marking scheme | Rubric, teacher agreement |
| Software engineering | Follow the conventions of a specific codebase | Automated tests |
| Low-resource languages | Adapt a multilingual model to one language or dialect | Rubric, native speakers |
| Research on PEFT | Study rank, scaling, forgetting and weight geometry | The measures in Sections 4 and 5 |

Fine-tuning is a poor fit where facts change often, where answers must be traceable to a source, or where explicit rules already solve the problem. A well-designed prompt should be included as a baseline before any fine-tuning result is reported.

## 7. Limitations

1. **Scale.** The experiment uses a very small synthetic model. The ranking of methods should not be expected to transfer to full-size models.
2. **One seed.** Variation between training runs was not measured.
3. **Shared learning rate.** Methods were not tuned individually, which disadvantages LoRA+ in particular.
4. **Different scaling.** With the settings in Section 2, rsLoRA's scaling is 5.7, 2.8 and 1.4 at ranks 2, 8 and 32, against 2 for LoRA. Differences between them reflect scaling strength as well as its dependence on rank.
5. **Small test sets.** Eleven general questions give a coarse estimate of retention: one question is worth 9 points.
6. **Untested paths.** The code has not yet been run on a full-size model, on a GPU, in 4-bit mode or with live language-model judges.
7. **Duplicate detection** finds near-copies, not questions that have been fully reworded.

## 8. Reproduction

The experiment runs on a CPU. It took about eight minutes on two cores.

```bash
pip install -r requirements.txt
python demo.py            # trains and evaluates all configurations (Section 5.2)
python decompose.py       # direction and magnitude analysis (Section 5.3)
python figures.py         # Figures 1, 2 and 4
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
| `examples/prepare.py` | Task data: order routing (synthetic), service dialogues ([ABCD](https://github.com/asappresearch/abcd), MIT), search relevance ([WANDS](https://github.com/wayfair/WANDS), MIT) |
| `examples/messages.py` | Message classification with a separate, explicit policy |
| `docs/demo_scorecard.csv`, `docs/decomposition.csv` | Complete results |

## References

1. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. D. Kalajdzievski. *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA.* 2023. [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)
3. S. Hayou, N. Ghosh, B. Yu. *LoRA+: Efficient Low Rank Adaptation of Large Models.* 2024. [arXiv:2402.12354](https://arxiv.org/abs/2402.12354)
4. S.-Y. Liu, C.-Y. Wang, H. Yin, P. Molchanov, Y.-C. F. Wang, K.-T. Cheng, M.-H. Chen. *DoRA: Weight-Decomposed Low-Rank Adaptation.* ICML 2024. [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
5. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
6. D. Biderman, J. Portes, J. J. Gonzalez Ortiz, et al. *LoRA Learns Less and Forgets Less.* TMLR, 2024. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)
7. L. Zheng, W.-L. Chiang, Y. Sheng, et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 Datasets and Benchmarks Track. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)

## Acknowledgements and licence

The code, experiments and text were prepared with the assistance of Claude, an AI model by Anthropic. This is an independent project and has not been peer reviewed. Released under the MIT licence.
