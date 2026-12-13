"""T13b: the diagnostic ell_scale knob scales only the ℓ-table bias and leaves the model otherwise intact."""
import torch

from palimpsa.model import PalimpsaLM

from helpers import activate_channels, tiny_config


def _inputs(seed=0, length=48):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 5, (2, length), generator=gen)


@torch.no_grad()
def test_ell_scale_default_is_one():
    assert tiny_config("symA").ell_scale == 1.0


@torch.no_grad()
def test_ell_scale_zero_equals_zeroed_table():
    """α=0 keeps the learned forget gates: same output as the same weights with b_free zeroed."""
    torch.manual_seed(0)
    model = activate_channels(PalimpsaLM(tiny_config("symA")).double().eval())
    x = _inputs()
    with_table = model(x)
    model.cfg.ell_scale = 0.0
    without = model(x)
    model.cfg.ell_scale = 1.0
    for block in model.blocks:
        block.attn.b_free.zero_()
    assert (without - model(x)).abs().max().item() <= 1e-12
    assert (with_table - without).abs().max().item() > 1e-6  # the table does change the output


@torch.no_grad()
def test_ell_scale_only_touches_ell_variants():
    torch.manual_seed(0)
    base = PalimpsaLM(tiny_config("base")).double().eval()
    x = _inputs()
    y = base(x)
    base.cfg.ell_scale = 0.0
    assert (base(x) - y).abs().max().item() == 0.0


@torch.no_grad()
def test_ell_scale_half_matches_half_table():
    torch.manual_seed(0)
    model = activate_channels(PalimpsaLM(tiny_config("ell_nope")).double().eval())
    x = _inputs()
    model.cfg.ell_scale = 0.5
    half = model(x)
    model.cfg.ell_scale = 1.0
    for block in model.blocks:
        block.attn.b_free.mul_(0.5)
    assert (half - model(x)).abs().max().item() <= 1e-12
