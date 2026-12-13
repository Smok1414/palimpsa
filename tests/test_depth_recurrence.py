import pytest
import torch

from helpers import tiny_config
from palimpsa.depth_recurrence import FrozenDepth, schedules
from palimpsa.model import PalimpsaLM


@pytest.mark.parametrize("variant", ["base", "symA", "symA_rope", "ell_rope"])
@torch.inference_mode()
def test_tied_passes_agree_with_causal_reference(variant):
    torch.manual_seed(21)
    model = PalimpsaLM(tiny_config(variant)).double().eval()
    for block in model.blocks:
        if block.attn.b_free is not None:
            block.attn.b_free.uniform_(-.5, .5)
    ids = torch.tensor([[0, 1, 2, 1, 2, 1, 2, 3], [0, 3, 3, 3, 1, 3, 3, 3]])
    native = FrozenDepth(model, range(len(model.blocks)))
    torch.testing.assert_close(native(ids), model(ids), rtol=0, atol=0)
    repeated = FrozenDepth(model, (0, 1, 0, 1))
    full = repeated(ids)
    altered = ids.clone()
    altered[:, 5:] += 1
    torch.testing.assert_close(repeated(altered)[:, :5], full[:, :5], atol=1e-11, rtol=0)
    logits, state = repeated.prefill(ids[:, :4], 8)
    torch.testing.assert_close(logits, full[:, 3:4], atol=1e-8, rtol=1e-6)
    pointers = [t.data_ptr() for layer in state.layers for t in layer if t is not None]
    assert len(set(pointers)) == len(pointers)
    with pytest.raises(ValueError):
        native.append(ids[:, 4:5], state)
    for j in range(4, 8):
        result = repeated.append(ids[:, j:j+1], state)
        torch.testing.assert_close(result, full[:, j:j+1], atol=2e-7, rtol=1e-6)


def test_schedule_grid_has_all_positions():
    native, *rest = list(schedules(6))
    assert native[-1] == tuple(range(6))
    for kind, start, width, t, order in rest:
        if kind == "extra":
            assert len(order) == 6 + (t-1)*width
            assert order[start:start+width*t] == tuple(range(start, start+width))*t
        else:
            assert len(order) == 6

