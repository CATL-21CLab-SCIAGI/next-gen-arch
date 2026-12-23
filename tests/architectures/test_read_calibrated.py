"""Reference checks for Current and Successor History KDA."""

import math

import pytest
import torch
from torch.nn import functional as F

from archlab.architectures.read_calibrated import ReadCalibratedKDA, _unit_key, successor_history


def test_successor_history_masks_documents_and_shifts_targets() -> None:
    lookup = torch.ones((1, 9, 1, 1), dtype=torch.float64)
    keys = torch.zeros_like(lookup)
    values = torch.arange(9, dtype=torch.float64).view_as(lookup)
    documents = torch.tensor([[0, 0, 0, 0, 0, 1, 2, 2, 2]], dtype=torch.int32)
    recovered_key, recovered_value = successor_history(lookup, keys, values, documents, 2)
    expected = torch.tensor([0, 0, 1, 1.5, 2.5, 0, 0, 0, 7], dtype=torch.float64)
    torch.testing.assert_close(recovered_key, keys)
    torch.testing.assert_close(recovered_value.flatten(), expected)


def test_current_history_read_matches_prewrite_residual_with_gradients() -> None:
    torch.manual_seed(540)
    model = ReadCalibratedKDA(16, heads=2, head_dim=4, history_rank=8, first_history_window=3, repeat_history_window=1).double()
    with torch.no_grad():
        model.current_gate.normal_(std=0.1)
        model.current_bias.fill_(0.14)
        model.affinity_gate.fill_(-0.12)
        model.history_gain.fill_(0.22)
    hidden = torch.randn((2, 9, 16), dtype=torch.float64, requires_grad=True)
    docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 2, 2, 2, 2, 2, 2]], dtype=torch.int32)
    window = 3
    actual = model._read(hidden, docs, window)

    query = _unit_key(model._project(hidden, model.q_proj, model.q_conv, docs))
    key = _unit_key(model._project(hidden, model.k_proj, model.k_conv, docs))
    value = model._project(hidden, model.v_proj, model.v_conv, docs)
    beta = model.b_proj(hidden).sigmoid()
    decay = (-model.A_log.exp()[:, None] * F.softplus(model.f_proj(hidden).reshape_as(query) + model.dt_bias)).exp()
    gamma = (
        F.linear(hidden, model.current_gate, model.current_bias) + model.affinity_gate * (query * key).sum(-1)
    ).tanh()
    replay = F.linear(F.linear(hidden, model.history_basis), model.history_basis.T) * math.sqrt(16 / 8)
    keys = _unit_key(model._project(replay, model.k_proj, model.k_conv, docs))
    values = model._project(replay, model.v_proj, model.v_conv, docs)
    from_history = successor_history(key, keys, values, docs, window)
    state = hidden.new_zeros((2, 2, 4, 4))
    by_token = []

    def read(address, matrix, token):
        return torch.einsum("bhd,bhdv->bhv", address[:, token], matrix)

    for position in range(hidden.shape[1]):
        if position:
            state = state * (docs[:, position] == docs[:, position - 1])[:, None, None, None]
        state = decay[:, position].unsqueeze(-1) * state
        error = value[:, position] - read(key, state, position)
        write = beta[:, position].unsqueeze(-1) * error
        state = state + torch.einsum("bhd,bhv->bhdv", key[:, position], write)
        history_error = from_history[1][:, position] - read(from_history[0], state, position)
        extra = (gamma[:, position] * (1 - beta[:, position])).unsqueeze(-1) * error
        extra = extra + model.history_gain.tanh()[None, :, None] * history_error
        by_token.append((read(query, state, position) + extra) / math.sqrt(4))

    expected = torch.stack(by_token, dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-13)
    inputs = (hidden, model.current_gate, model.history_gain, model.history_basis)
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-13, rtol=2e-13)


def test_read_calibrated_source_parameter_budget_and_seeded_history() -> None:
    model = ReadCalibratedKDA(768)
    replaced_attention = (1280 + 768) * 768
    assert sum(parameter.numel() for parameter in model.parameters()) - replaced_attention == 414_864
    assert torch.count_nonzero(model.history_gain) == 0
    assert torch.count_nonzero(model.current_gate) == 0
    torch.testing.assert_close(model.history_basis @ model.history_basis.T, torch.eye(96), atol=5e-7, rtol=5e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TileLang packed KDA requires CUDA")
def test_tilelang_read_calibrated_matches_packed_reference_and_backpropagates() -> None:
    torch.manual_seed(540)
    model = ReadCalibratedKDA(32, heads=2, head_dim=128, history_rank=8)
    with torch.no_grad():
        model.current_bias.fill_(0.14)
        model.history_gain.fill_(0.22)
    model = model.to(device="cuda", dtype=torch.bfloat16)
    reference = ReadCalibratedKDA(32, heads=2, head_dim=128, history_rank=8).eval()
    reference.load_state_dict(model.state_dict())
    inputs = torch.randn((2, 128, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    docs = torch.stack((torch.arange(128) // 37, torch.arange(128) // 53)).to(torch.int32)
    for visit in (0, 1):
        actual = model(inputs, docs.cuda(), visit_idx=visit)
        expected = reference(inputs.detach().float().cpu(), docs, visit_idx=visit)
        torch.testing.assert_close(actual.detach().float().cpu(), expected, atol=0.008, rtol=0.05)
        actual.float().square().mean().backward()
    for gradient in (inputs.grad, model.current_bias.grad, model.history_gain.grad, model.history_basis.grad):
        assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
