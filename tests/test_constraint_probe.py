"""Regression checks for the CPU probe's causal mask and whole-row decision."""
import torch
from torch.nn import functional as F

from scripts.constraint_probe_data import make_data
from scripts.constraint_probe_model import Reader
from scripts.constraint_probe_run import oracle_check


def test_source_matches_exhaustive_omission_and_ignores_future_tokens():
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(48, 9, 24, generator=gen)
    lengths = 2 + torch.arange(len(x)) % 6
    # Include jointly consistent examples and uniquely repairable examples.
    x[:16, :, :8] = 0
    x[16:32, :, :8] = -.9
    x[16:32, 0, :8] = 1.
    x[16:32, :, 8:16] = -3
    reader = Reader("source", 24)
    with torch.no_grad():
        reader.writer.weight.copy_(torch.eye(24))
        h, q, source, status = reader(x, lengths)
        altered = x.clone()
        altered[torch.arange(9)[None, :] >= lengths[:, None]] = 100
        for actual, expected in zip(reader(altered, lengths), (h, q, source, status)):
            torch.testing.assert_close(actual, expected)
        for i, n in enumerate(lengths.tolist()):
            center, width, _ = x[i, :n].chunk(3, -1)
            lo = (center.tanh() - F.softplus(width)).clamp(min=-1)
            hi = (center.tanh() + F.softplus(width)).clamp(max=1)
            valid = []
            for omit in [-1, *range(n)]:
                keep = torch.arange(n) != omit
                left, right = lo[keep].amax(0), hi[keep].amin(0)
                if (left <= right).all():
                    projected = q[i].clamp(left, right)
                    valid.append(((projected-q[i]).square().sum().item(), omit, projected))
                    if omit == -1:
                        break
            if valid:
                _, index, candidate = min(valid, key=lambda item: item[:2])
                assert source[i] == index
                torch.testing.assert_close(h[i], candidate)
            else:
                assert status[i] == 2
                torch.testing.assert_close(h[i], q[i])


def test_generator_pairs_interventions_before_scoring():
    for family in ("register", "scope"):
        rows = make_data("endpoint", family, 64, 731)
        result = oracle_check(rows)
        assert result["correct"] == result["n"] > 0
        for row in rows:
            i = row["pair"]*4 + row["world"]*2 + row["task"]
            peer = rows[i ^ 2]
            assert peer["task"] == row["task"]
            assert peer["culprit"] == row["culprit"]
            assert peer["truth"] == (row["truth"] + 2) % 4
            if row["pair"] % 8 in (1, 3):
                clean = rows[i-4]
                assert clean["scenario"] == "clean"
                assert [j for j, (a,b) in enumerate(zip(clean["values"], row["values"])) if a!=b] == [row["culprit"]]
                assert clean["text"].rsplit("\n", 2)[1:] == row["text"].rsplit("\n", 2)[1:]
                start, end = row["source_span"]
                old_start, old_end = clean["source_span"]
                assert clean["text"][:old_start] == row["text"][:start]
                assert clean["text"][old_end:] == row["text"][end:]
                assert clean["text"][old_start:old_end] != row["text"][start:end]
