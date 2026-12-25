# peft-bench

Which fine-tuning method, at which size, for your task? Train the candidates, score every version, and get one answer you can defend.

PEFT means parameter-efficient fine-tuning: the big model stays frozen and only a small add-on is trained. LoRA is the best-known kind. This tool compares **LoRA, rsLoRA, LoRA+ and DoRA** at several sizes, with one config file per job.

![Weights changing during training](docs/network.gif)

*The demo model learning. Dots are parts of the model, sized by how much they changed. Waves show which changes feed later parts. LoRA at rank 2 first, then rank 32. Open `docs/network.html` in a browser for the interactive version.*

## Try it in about ten minutes, no GPU

```
pip install -r requirements.txt
python demo.py
```

The demo builds a tiny model that can count, then teaches it a second skill with four methods at three sizes. A good version learns the new skill **and** still counts.

![Demo results](docs/sweep.png)

What came out:

- **Bigger was worse.** LoRA at rank 32 never fully learned the new skill and lost nearly all of the old one. Rank 2 learned it and kept 91%.
- **DoRA at rank 2 did as well,** and kept all of the old skill in this run. The gap is too small to call on these few tests, so the simpler method wins.
- **LoRA+ failed here,** but it is not a fair verdict on LoRA+. All methods share one learning rate, and LoRA+ multiplies it for half of its weights. It needs its own, lower setting.

This is a toy model with made-up data and a single random seed. It shows how the tool behaves, not which method is best in general. All numbers are in `docs/demo_scorecard.csv`.

## Use it on a real model

```
pip install bitsandbytes                      # for 4-bit training (QLoRA) on an NVIDIA GPU
python tune.py config.yaml --dry-run          # checks your data and shows the workload
python tune.py config.yaml
```

You bring two files, `train.jsonl` and `tests.jsonl`. `config.yaml` explains every setting.

**Status:** tested end to end on the tiny model, on a CPU. Not yet run on a full-size model, on a GPU, in 4-bit mode, or with live AI judges.

## How it decides

1. **Clean.** Training lines that are nearly the same as a test question are dropped.
2. **Train.** Every method at every size, with several versions saved per run.
3. **Score.** By exact answers, or by a panel of AI judges who grade against your reference answer and never see which version wrote what. Answers they disagree on go into a sheet for a person to grade.
4. **Rule out forgetting.** A version must keep at least 90% of the base model's general score.
5. **Pick.** The best task score wins. If versions are too close to call, the smallest and simplest does.
6. **Confirm.** The winner meets the base model once more on tests that were locked away, with a 95% range on the gain.

If the winner is the largest or smallest size tried, the next size is tried too. Interrupted runs carry on where they stopped.

## Files

| File | What it does |
| --- | --- |
| `tune.py` | The whole comparison, from one config file |
| `train_lora.py` | One training run |
| `track_versions.py` | Charts how one run evolved |
| `neural_view.py` | The animated network view |
| `compare_weights.py` | Compares the weights of any two full models |
| `examples/prepare.py` | Builds test cases: order routing (made-up data), service agent steps ([ABCD](https://github.com/asappresearch/abcd), MIT), search relevance ([WANDS](https://github.com/wayfair/WANDS), MIT) |
| `examples/messages.py` | Example: a model reads customer messages, plain code applies the policy |

## Limits

- All methods share one learning rate. For a final decision, give each its own.
- Use more than one seed before trusting a small gap.
- The duplicate check catches near copies, not questions reworded from scratch. Read through your test set yourself.
- Weight changes aren't measured for DoRA, so it is missing from the network view.
- Before fine-tuning at all, check that a good prompt doesn't already do the job.

Written with Claude, an AI assistant. MIT licence.
