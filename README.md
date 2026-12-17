<h1 align="center">Tracking the Emergence and Causal Role of Internal Representations</h1>

<p align="center">
<b>Angelina Chen, Falak Raheja, Amy Wang</b><br>
</p>

<p align="center">
<b>Checkpoints and results:</b> <a href="https://huggingface.co/angelinachen/training-dynamics-interp">huggingface.co/angelinachen/training-dynamics-interp</a>
</p>

---

## Overview

**Do transformers causally rely on linguistic features as soon as they become decodable, or does the use emerge later in training?**

We train small transformer language models from scratch and track, checkpoint by checkpoint, when a
grammatical feature first becomes *readable* from the model's internal values and when the model first
*relies on it*. The feature is the singular or plural number of a sentence's subject, and "relying on it"
means choosing the correct verb ("the keys **are**", not "is"). The headline measurement is the **lag**
between those two moments.

## Key findings

- **Readable long before used.** On WikiText-103 (3 models, 20,000 steps each), subject number is readable
  by about step 200 but the model only starts to depend on it about 1,400 to 3,000 steps later. On a tiny
  generated grammar the lag is much shorter, 77 to 214 steps.
- **Readable is not the same as used.** A distractor noun's number is just as readable but erasing it never
  changes the verb choice.
- **Needed and enough.** Erasing the number removes the model's whole agreement preference, and adding it
  flips the verb choice (0.90 to 0.97 of the way), both far more than random controls of the same size.
- **Determiner-noun agreement ("this book" / "these books")** is learned much earlier than subject-verb
  agreement, but we found no clear evidence that the two share a number direction.

## Method

![What is measured](docs/img/fig_method.png)

*For one saved snapshot of the model and one sentence we look at the hidden state at the subject word and
at the last word before the verb. We ask whether the subject's number can be **read** from it, and whether
the model **uses** it. Repeating this at every snapshot gives two curves, and the gap between them is the lag.*

**Models and data.** A small decoder-only transformer (6 layers, 8 heads, 256 dimensions, about 7M
parameters) is trained from scratch on WikiText-103 for 20,000 steps, with three random seeds. A second,
much smaller setting uses a generated agreement grammar (60 nouns, 20 verb pairs, a 2-layer model) where the
correct mechanism is known. Checkpoints are saved densely early, spaced out later, and added automatically
when the loss changes sharply, so the early part of training is well covered.

**Test sentences.** Minimal pairs in six sentence types: no distractor, an adverb, and a prepositional or
relative-clause distractor noun that has the same or the opposite number as the subject. For each, the model
sees the sentence up to the verb and we compare log P(correct verb) with log P(wrong verb).

**1. Behavior.** Accuracy and the log-probability margin between the correct and wrong verb, per sentence
type, plus held-out perplexity.

**2. Decodability (can it be read?).** A linear probe is trained at every layer to predict the subject's
number from the hidden state at the subject word, at the last word before the verb, and at a distractor noun
(a control). Probes are tested on nouns they never saw in training, so they cannot memorize words, and scored
against the same probe on the untrained model (step 0).

**3. Causal use (does the model depend on it?).** We change the hidden state at one position and measure how
much the correct verb's advantage drops, always against a random control of the same size:
- **Erase** the number direction (LEACE linear concept erasure), at one position at a time.
- **Swap** the hidden state with that of the same sentence with the subject's number flipped (activation patching).
- **Add** the plural-minus-singular direction to see whether it is enough to flip the verb choice (steering).
- **Switch off** the most important attention heads.

**Onset and lag.** Each curve is rescaled from its starting value to its final value. Its **onset** is the
first training step at which it has covered half of its total change and stays there for three more
checkpoints, with minimum sizes so that noise is not counted. With `A(s)` the probe accuracy and `E(s)` the
erasure effect at step `s`:

```
t_dec = min{ s : (A(s) - A(0)) / (A(S) - A(0)) >= 1/2 }
t_use = min{ s : (E(s) - E(0)) / (E(S) - E(0)) >= 1/2 }
lag   = t_use - t_dec
```

A feature that is readable but never used, such as the distractor noun's number, shows up as a decodability
onset with no causal onset.

## Contributions and significance

**Contributions**

- **Timing across training.** Most interpretability work studies a finished model. We follow the same model
  through training and measure when a feature becomes readable and when the model starts to depend on it, and
  we report the gap between them as the lag.
- **Careful measurement.** Probes are tested on unseen nouns and compared with the untrained model. Every
  causal test (erasing, swapping, adding the information, switching off attention heads) has a random control
  of the same size, and a distractor noun checks that the causal test can answer "no".
- **A pipeline and open results.** Training, probing, interventions and lag analysis in one codebase, with
  every checkpoint and result file released.

**Why it matters.** Probing is the standard way to ask what a model "knows": train a classifier to read a
property from the model's internal values, and if it works, say the model has it. Our result shows how
misleading that can be. The subject's number was readable by about step 200, but the model did not depend on it
until 1,400 to 3,000 steps later. A probe alone would have said the model used number from the start.

That changes how results should be read and used:

- **Reading interpretability results.** "A probe can read X from the model" does not mean "the model uses X".
  Before claiming a model relies on a feature, change the feature and check that the behavior changes, against
  a random change of the same size.
- **Studying when models learn things.** If you track training with probes, you may date a skill's appearance
  thousands of steps too early. The same feature gave two very different answers to "when did it appear?"
  depending on whether we asked the probe or the causal test.
- **Editing or steering a model.** Changing a feature only works where the model uses it. Adding the number
  direction flipped the verb choice 90 to 97 percent of the way at the right positions and layers, and
  far less elsewhere (about 0 to 0.3), so the same tests show where an edit will take effect.

A simple recipe follows from this: probe first, then erase, swap or add the feature with controls, and report
both.

**What this does not show.** That readable does not mean used is not new; earlier work raises it (see the
report's references). What is new is the timing across training. The models are small and the skill is only
partly learned, there are three seeds, and one skill was studied end to end. The determiner-noun test was
inconclusive, so we make no claim about a general rule.

## Reproduce

```bash
pip install -e ".[dev]"
pytest

python -m tdi.prepare_data --config configs/base.yaml            # WikiText-103
python -m tdi.train --config configs/base.yaml --seed 0 --out-dir <folder>
python -m tdi.probing.run --run <run folder> --n-examples 4000
python -m tdi.interventions.run --run <run folder> --device mps --every 3
python -m tdi.analysis.analyze --runs <run folder> [<run folder> ...] --out analysis_out
```

`scripts/run_wikitext_seed.sh <seed>` chains training, probing and interventions for one seed.
Extra tests: `tdi.interventions.steering` (adding the number direction) and `tdi.determiner`
(determiner-noun agreement). Checkpoints load with `tdi.checkpoints.load_checkpoint`.

```
configs/         base.yaml (WikiText-103), synthetic_debug.yaml (generated grammar)
src/tdi/         model, training, data, agreement evals, probing/, interventions/, analysis/
tests/           pytest suite
docs/            proposal and figures
report/          final report (LaTeX source, PDF, figures)
```

## Proposal

The original project proposal is in [docs/proposal.md](docs/proposal.md).
