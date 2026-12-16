import numpy as np
import torch

from tdi import synthetic
from tdi.config import ModelConfig
from tdi.data import train_tokenizer
from tdi.encoding import counterfactual_pairs, encode_examples
from tdi.interventions.steering import (class_mean_difference, fit_directions, signed_steer_hook,
                                        steering_effects)
from tdi.model import GPT


def setup():
    lex = synthetic.make_lexicon()
    tok = train_tokenizer(iter(synthetic.generate_corpus(3000, 1, lex)), 1024)
    torch.manual_seed(0)
    m = GPT(ModelConfig(n_layer=2, n_head=2, d_model=16), vocab_size=1024, block_size=32).eval()
    fit = encode_examples(tok, synthetic.build_pairs(40, 5, lex, "train"))
    clean, corrupt = counterfactual_pairs(tok, synthetic.build_pairs(40, 6, lex, "train"))
    return m, fit, clean, corrupt


def test_signed_hook_adds_scaled_vector_at_each_examples_position():
    x = torch.zeros(3, 4, 2)
    out = signed_steer_hook(torch.tensor([1.0, 2.0]), torch.tensor([1.0, -1.0, 0.0]),
                            torch.tensor([0, 3, 1]))(x)
    assert torch.equal(out[0, 0], torch.tensor([1.0, 2.0]))
    assert torch.equal(out[1, 3], torch.tensor([-1.0, -2.0]))
    assert out[2].abs().sum() == 0 and out.abs().sum() == 6


def test_class_mean_difference():
    X = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 2.0]])
    assert np.allclose(class_mean_difference(X, np.array([0, 1, 1])), [3.0, 1.0])


def test_zero_strength_has_no_effect_and_output_shape():
    m, fit, clean, corrupt = setup()
    dirs = fit_directions(m, fit, "cpu")
    assert dirs.shape == (3, 2, 16)
    df = steering_effects(m, clean, corrupt, dirs, "cpu", alphas=(0.0, 1.0), n_random=2)
    assert len(df) == 3 * 2 * 2
    assert df[df.alpha == 0.0].flip.abs().max() < 1e-6
    assert (df.random_sd >= 0).all()
