"""Sufficiency test: adding the number direction should push the verb choice the other way.

Removal (LEACE) shows the number information is *needed*. Here we test whether it is *enough*:
for each sentence we add (plural minus singular) times the average difference between plural and
singular subjects, with the sign set to push the sentence toward the opposite number, at one
position and layer. The effect is reported on the same scale as activation patching:
    (LD_steered - LD_clean) / (LD_corrupt - LD_clean)
where LD = log P(clean-correct verb) - log P(clean-wrong verb) and "corrupt" is the same sentence
with the subject's number flipped. 1 means steering flips the verb choice as fully as really
changing the subject; 0 means no effect. The control adds a random direction of the same length.

python -m tdi.interventions.steering --run <run folder> --every 3
Writes <run>/steering_results.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .. import synthetic
from ..checkpoints import list_checkpoints, load_checkpoint
from ..config import Config
from ..data import load_tokenizer
from ..encoding import counterfactual_pairs, encode_examples, pad_batch
from ..probing.activations import collect_residuals
from ..probing.features import FEATURES
from ..train import pick_device
from .patching import SITES

SITE_FEATURE = {"subject": "subj_number@subj", "last": "subj_number@last"}


def signed_steer_hook(vec: torch.Tensor, scale: torch.Tensor, pos: torch.Tensor):
    """Adds scale[b] * vec to the residual of example b at position pos[b]."""
    def hook(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        r = torch.arange(x.shape[0], device=x.device)
        out[r, pos.to(x.device)] += scale.to(x).unsqueeze(1) * vec.to(x)
        return out
    return hook


def class_mean_difference(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean of class 1 (plural) minus mean of class 0 (singular), not normalized."""
    return X[y == 1].mean(0) - X[y == 0].mean(0)


def fit_directions(model, fit_items, device) -> torch.Tensor:
    """[n_layer + 1, len(SITES), d_model] plural-minus-singular directions from `fit_items`."""
    resid = collect_residuals(model, fit_items, device)
    out = torch.zeros(resid.shape[0], len(SITES), resid.shape[-1])
    for j, site in enumerate(SITES):
        s = FEATURES[SITE_FEATURE[site]](fit_items)
        for layer in range(resid.shape[0]):
            X = resid[layer, s.ex, s.pos].numpy()
            out[layer, j] = torch.tensor(class_mean_difference(X, s.y), dtype=torch.float32)
    return out


@torch.no_grad()
def steering_effects(model, clean, corrupt, directions: torch.Tensor, device, alphas=(1.0,),
                     n_random: int = 5, seed: int = 0, batch_size: int = 256) -> pd.DataFrame:
    """Normalized flip fraction per (layer, site, alpha), for the number direction and for
    random directions of the same length. Returns a long-format DataFrame."""
    was = model.training
    model.eval()
    n_pos = directions.shape[0]
    g = torch.Generator().manual_seed(seed)
    rand_dirs = torch.randn(n_random, n_pos, len(SITES), directions.shape[-1], generator=g)
    rand_dirs = rand_dirs / rand_dirs.norm(dim=-1, keepdim=True) * directions.norm(dim=-1, keepdim=True)

    acc: dict = {}
    ld_clean, ld_corrupt = [], []
    for i in range(0, len(clean), batch_size):
        c, k = clean[i : i + batch_size], corrupt[i : i + batch_size]
        idx_c, lens = pad_batch(c)
        idx_k, _ = pad_batch(k)
        idx_c, idx_k = idx_c.to(device), idx_k.to(device)
        r = torch.arange(len(c), device=device)
        cid = torch.tensor([it.correct_id for it in c], device=device)
        wid = torch.tensor([it.wrong_id for it in c], device=device)
        # push toward the opposite number: +1 for singular sentences, -1 for plural ones
        sign = torch.tensor([1.0 if it.example.subject_number == "sg" else -1.0 for it in c], device=device)
        pos = {"subject": torch.tensor([it.word_end[1] for it in c], device=device),
               "last": (lens - 1).to(device)}

        def ld(logits):
            last = torch.log_softmax(logits[r, (lens - 1).to(device)].float(), -1)
            return (last[r, cid] - last[r, wid]).cpu()

        ld_corrupt.append(ld(model(idx_k)[0]))
        ld_clean.append(ld(model(idx_c)[0]))
        for l in range(n_pos):
            for j, site in enumerate(SITES):
                for a in alphas:
                    lg, _ = model(idx_c, resid_hooks={l: signed_steer_hook(directions[l, j], sign * a, pos[site])})
                    acc.setdefault((l, site, a, "dir"), []).append(ld(lg))
                    for q in range(n_random):
                        lg, _ = model(idx_c, resid_hooks={l: signed_steer_hook(rand_dirs[q, l, j], sign * a, pos[site])})
                        acc.setdefault((l, site, a, q), []).append(ld(lg))
    model.train(was)
    base, cor = torch.cat(ld_clean).mean(), torch.cat(ld_corrupt).mean()
    denom = float(cor - base)

    def flip(vals):
        return float(torch.cat(vals).mean() - base) / denom if abs(denom) > 1e-6 else 0.0

    rows = []
    for l in range(n_pos):
        for j, site in enumerate(SITES):
            for a in alphas:
                rnd = [flip(acc[(l, site, a, q)]) for q in range(n_random)]
                rows.append({"layer": l, "site": site, "alpha": a,
                             "flip": flip(acc[(l, site, a, "dir")]),
                             "random_mean": float(np.mean(rnd)), "random_sd": float(np.std(rnd)),
                             "direction_norm": float(directions[l, j].norm())})
    return pd.DataFrame(rows)


def _examples(cfg: Config, n: int, seed: int):
    split = "train" if cfg.data.corpus == "synthetic" else "all"
    return synthetic.build_pairs(max(1, n // len(synthetic.CONDITIONS)), seed, synthetic.make_lexicon(), split)


def run(run_dir, device: str = "cpu", every: int = 1, n_examples: int = 2000,
        alphas=(0.5, 1.0, 2.0), n_random: int = 5, steps: list[int] | None = None) -> pd.DataFrame:
    run_dir = Path(run_dir)
    cfg = Config.from_dict(yaml.safe_load((run_dir / "config.yaml").read_text()))
    dev = pick_device(device)
    tok = load_tokenizer(cfg.data.dir)
    fit_items = encode_examples(tok, _examples(cfg, n_examples, 777))
    clean, corrupt = counterfactual_pairs(tok, _examples(cfg, n_examples, 888))
    ckpts = list_checkpoints(run_dir)
    ckpts = [c for c in ckpts if c[0] in set(steps)] if steps else ckpts[::every]
    out = []
    for k, (step, path) in enumerate(ckpts):
        model, _, _ = load_checkpoint(path, dev)
        df = steering_effects(model, clean, corrupt, fit_directions(model, fit_items, dev), dev,
                              alphas=alphas, n_random=n_random)
        df.insert(0, "step", step)
        out.append(df)
        print(f"steered checkpoint {k + 1}/{len(ckpts)} (step {step})", flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(run_dir / "steering_results.csv", index=False)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--n-examples", type=int, default=2000)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--n-random", type=int, default=5)
    ap.add_argument("--steps", type=int, nargs="*")
    a = ap.parse_args()
    df = run(a.run, a.device, a.every, a.n_examples, tuple(a.alphas), a.n_random, a.steps)
    print(f"wrote {a.run}/steering_results.csv ({len(df)} rows)")


if __name__ == "__main__":
    main()
