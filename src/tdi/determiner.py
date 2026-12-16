"""Determiner-noun agreement ("this book" / "these books"): does it share the number signal?

Subject-verb agreement and determiner-noun agreement are different skills, but both need the
model to track singular vs plural. If the model uses one shared number direction, then
  1. a probe trained to read subject number in subject-verb sentences should also read the
     number of "this" / "these" (transfer), and
  2. adding the subject-verb number direction at the determiner should push the next noun toward
     the other number (steering).

Sentences end at the determiner, e.g. "She looked at these", and the model must pick the plural
form of a noun over its singular form ("books" over "book"). The score is
log P(matching noun form) - log P(other noun form), the same kind of margin as in agreement.

python -m tdi.determiner --run <run folder> --every 3
Writes <run>/determiner_results.csv (one row per checkpoint and layer, plus behavior columns).
"""
from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import synthetic
from .checkpoints import list_checkpoints, load_checkpoint
from .config import Config
from .data import load_tokenizer
from .encoding import EncodedExample, encode_examples, pad_batch
from .evals.agreement import logit_diffs
from .interventions.steering import fit_directions, signed_steer_hook
from .probing.activations import collect_residuals
from .probing.features import FEATURES
from .train import pick_device

FRAMES = ["She looked at", "We talked about", "They found", "He wrote about", "I remember",
          "Nobody noticed", "Everyone liked", "You should read"]
DETERMINERS = {("this", "sg"): "this", ("this", "pl"): "these",
               ("that", "sg"): "that", ("that", "pl"): "those"}


@dataclass
class DetExample:
    words: list[str]
    number: str  # number of the determiner: "sg" | "pl"
    noun: tuple[str, str]  # (singular, plural)


def build_det_examples(n: int, seed: int) -> list[DetExample]:
    """n sentences ending at a determiner, with a noun whose forms the model must choose between.
    Half singular, half plural; "this/these" and "that/those" alternate."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        frame = rng.choice(FRAMES)
        num = "sg" if i % 2 == 0 else "pl"
        det = DETERMINERS[(rng.choice(["this", "that"]), num)]
        out.append(DetExample(frame.split() + [det], num, rng.choice(synthetic.NOUNS)))
    return out


def _to_example(d: DetExample, number: str | None = None) -> synthetic.Example:
    """Wrap as a synthetic.Example so the shared encoder and agreement scorer can be reused.
    `number` swaps the determiner to the other number (same frame) while keeping the noun."""
    words = d.words[:]
    if number is not None and number != d.number:
        fam = "this" if words[-1] in ("this", "these") else "that"
        words[-1] = DETERMINERS[(fam, number)]
    num = number or d.number
    correct, wrong = (d.noun[0], d.noun[1]) if d.number == "sg" else (d.noun[1], d.noun[0])
    return synthetic.Example(
        words=words, roles=["OTHER"] * (len(words) - 1) + ["DET"], lexemes=[None] * len(words),
        verb_idx=0, correct=correct, wrong=wrong, subject_number=num, attractor_number=None,
        condition="det_" + ("this" if words[-1] in ("this", "these") else "that"),
        subject=words[-1], distance=0,
    )


def encode_det(tok, ds: list[DetExample]) -> tuple[list[EncodedExample], list[EncodedExample]]:
    """(clean, corrupt) encoded lists, index-aligned. Corrupt swaps the determiner's number only;
    both keep the CLEAN sentence's correct/wrong noun ids so margins are comparable."""
    clean, corrupt = [], []
    for d in ds:
        a = encode_examples(tok, [_to_example(d)])
        b = encode_examples(tok, [_to_example(d, "pl" if d.number == "sg" else "sg")])
        if a and b and len(a[0].prefix_ids) == len(b[0].prefix_ids):
            clean.append(a[0])
            corrupt.append(b[0])
    return clean, corrupt


def transfer_auc(model, fit_items, det_items, device, n_fit: int | None = None) -> np.ndarray:
    """Per layer: train a linear probe on subject number read at the subject word of
    subject-verb sentences, then score (AUC) how well it separates singular from plural
    determiners at the determiner. 0.5 = no transfer, 1 = perfect transfer."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    r_fit = collect_residuals(model, fit_items, device)
    r_det = collect_residuals(model, det_items, device)
    s = FEATURES["subj_number@subj"](fit_items)
    det_pos = np.array([len(it.prefix_ids) - 1 for it in det_items])
    y_det = np.array([1 if it.example.subject_number == "pl" else 0 for it in det_items])
    out = np.zeros(r_fit.shape[0])
    for layer in range(r_fit.shape[0]):
        X = r_fit[layer, s.ex, s.pos].numpy()
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(X), s.y)
        Xd = r_det[layer, np.arange(len(det_items)), det_pos].numpy()
        out[layer] = roc_auc_score(y_det, clf.decision_function(sc.transform(Xd)))
    return out


@torch.no_grad()
def det_steering(model, clean, corrupt, directions: torch.Tensor, device, alpha: float = 1.0,
                 n_random: int = 3, seed: int = 0, batch_size: int = 256) -> np.ndarray:
    """Normalized flip fraction per layer: add the subject-verb number direction at the determiner
    (sign set toward the opposite number). 1 = as strong as really swapping this/these.
    Returns [n_layer + 1, 2] (direction, mean of random controls)."""
    was = model.training
    model.eval()
    n_pos = directions.shape[0]
    g = torch.Generator().manual_seed(seed)
    rand = torch.randn(n_random, n_pos, directions.shape[-1], generator=g)
    rand = rand / rand.norm(dim=-1, keepdim=True) * directions.norm(dim=-1, keepdim=True)
    acc: dict = {}
    ld_c, ld_k = [], []
    for i in range(0, len(clean), batch_size):
        c, k = clean[i : i + batch_size], corrupt[i : i + batch_size]
        idx_c, lens = pad_batch(c)
        idx_k, _ = pad_batch(k)
        idx_c, idx_k = idx_c.to(device), idx_k.to(device)
        r = torch.arange(len(c), device=device)
        cid = torch.tensor([it.correct_id for it in c], device=device)
        wid = torch.tensor([it.wrong_id for it in c], device=device)
        sign = torch.tensor([1.0 if it.example.subject_number == "sg" else -1.0 for it in c], device=device)
        pos = (lens - 1).to(device)

        def ld(logits):
            last = torch.log_softmax(logits[r, pos].float(), -1)
            return (last[r, cid] - last[r, wid]).cpu()

        ld_k.append(ld(model(idx_k)[0]))
        ld_c.append(ld(model(idx_c)[0]))
        for l in range(n_pos):
            lg, _ = model(idx_c, resid_hooks={l: signed_steer_hook(directions[l], sign * alpha, pos)})
            acc.setdefault((l, "dir"), []).append(ld(lg))
            for q in range(n_random):
                lg, _ = model(idx_c, resid_hooks={l: signed_steer_hook(rand[q, l], sign * alpha, pos)})
                acc.setdefault((l, q), []).append(ld(lg))
    model.train(was)
    base, cor = torch.cat(ld_c).mean(), torch.cat(ld_k).mean()
    denom = float(cor - base)

    def flip(v):
        return float(torch.cat(v).mean() - base) / denom if abs(denom) > 1e-6 else 0.0

    return np.array([[flip(acc[(l, "dir")]), np.mean([flip(acc[(l, q)]) for q in range(n_random)])]
                     for l in range(n_pos)])


def run(run_dir, device: str = "cpu", every: int = 1, n_examples: int = 2000, n_random: int = 3,
        steps: list[int] | None = None, site: str = "subject") -> pd.DataFrame:
    run_dir = Path(run_dir)
    cfg = Config.from_dict(yaml.safe_load((run_dir / "config.yaml").read_text()))
    dev = pick_device(device)
    tok = load_tokenizer(cfg.data.dir)
    split = "train" if cfg.data.corpus == "synthetic" else "all"
    lex = synthetic.make_lexicon()
    per = max(1, n_examples // len(synthetic.CONDITIONS))
    fit_items = encode_examples(tok, synthetic.build_pairs(per, 777, lex, split))
    clean, corrupt = encode_det(tok, build_det_examples(n_examples, 999))
    site_idx = {"subject": 0, "last": 1}[site]
    ckpts = list_checkpoints(run_dir)
    ckpts = [c for c in ckpts if c[0] in set(steps)] if steps else ckpts[::every]
    rows = []
    for k, (step, path) in enumerate(ckpts):
        model, _, _ = load_checkpoint(path, dev)
        ld = logit_diffs(model, clean, dev)
        auc = transfer_auc(model, fit_items, clean, dev)
        dirs = fit_directions(model, fit_items, dev)[:, site_idx]
        steer = det_steering(model, clean, corrupt, dirs, dev, n_random=n_random)
        for layer in range(len(auc)):
            rows.append({"step": step, "layer": layer, "det_acc": float((ld > 0).float().mean()),
                         "det_margin": float(ld.mean()), "transfer_auc": float(auc[layer]),
                         "steer_flip": float(steer[layer, 0]), "steer_random": float(steer[layer, 1]),
                         "direction_site": site})
        print(f"determiner checkpoint {k + 1}/{len(ckpts)} (step {step}) "
              f"acc={float((ld > 0).float().mean()):.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "determiner_results.csv", index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--n-examples", type=int, default=2000)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--steps", type=int, nargs="*")
    ap.add_argument("--site", choices=["subject", "last"], default="subject")
    a = ap.parse_args()
    df = run(a.run, a.device, a.every, a.n_examples, a.n_random, a.steps, a.site)
    print(f"wrote {a.run}/determiner_results.csv ({len(df)} rows)")


if __name__ == "__main__":
    main()
