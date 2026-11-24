"""Prompt masking, Bayes baseline, paired data and exact CPU resumption."""
import os

import pytest
import torch

from icl.softmax_onset.data import prompts, bayes_query, evaluate
from icl.softmax_onset.model import SoftmaxRegressor
from icl.softmax_onset.analysis import sustained_onset, median_onset
from icl.softmax_onset.study import recipe
from icl.softmax_onset.train import optimizer_for, run


def small_config():
    plan = dict(width=32, heads=4, initialization_std=.05,
                batch_size=8, evaluation_prompts=16, cores=1, steps=4,
                eval_every=2, muon_aux_lr=.001)
    return recipe(plan, "sgd", .01, 4, 3, 7, device="cpu")


def test_same_data_and_hidden_query_label():
    a = prompts(8, 3, 4, 99, "cpu")
    b = prompts(8, 3, 4, 99, "cpu")
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    prompt, target, w = a
    assert prompt.shape == (8, 4, 5)
    assert torch.count_nonzero(prompt[:, -1, -1]) == 0
    torch.testing.assert_close(target, (prompt[:, -1, :4] * w).sum(-1))


def test_onset_requires_two_consecutive_measurements():
    curve = [dict(step=step, learned_fraction=value)
             for step, value in [(0, 0), (100, .6), (200, .1), (300, .55), (400, .6)]]
    assert sustained_onset(curve, .5) == 300
    assert sustained_onset(curve, .8) is None


def test_median_onset_respects_censoring_and_unmeasured_cells():
    observed = [dict(completed=True, onset_50=200),
                dict(completed=True, onset_50=400),
                dict(completed=True, onset_50=None)]
    assert median_onset(observed, 3) == ("observed", 400)
    assert median_onset(observed[1:], 3) == ("unmeasured", None)
    observed[1]["onset_50"] = None
    assert median_onset(observed, 3) == ("censored", None)


def test_bayes_projection_and_label_pathway():
    prompt, target, w = prompts(32, 3, 4, 98, "cpu")
    oracle = bayes_query(prompt, w)
    assert oracle.shape == target.shape
    network = SoftmaxRegressor(4, 32, 4, .05, 7)
    measured = evaluate(network, prompt, target, oracle)
    assert all(torch.isfinite(torch.tensor(v)) for v in measured.values())
    x = prompt[:, :-1, :4]
    coefficients = torch.linalg.lstsq(x.transpose(1, 2), w).solution
    projection = (x.transpose(1, 2) @ coefficients.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(oracle, (projection * prompt[:, -1, :4]).sum(-1), atol=1e-5, rtol=1e-5)
    bigger, _, weights = prompts(16, 5, 4, 97, "cpu")
    torch.testing.assert_close(bayes_query(bigger, weights),
                               (bigger[:, -1, :4] * weights).sum(-1))


def test_softmax_normalization_and_gradient():
    model = SoftmaxRegressor(4, 32, 4, .05, 7)
    prompt, target, _ = prompts(8, 3, 4, 88, "cpu")
    ((model(prompt) - target).square().mean()).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_muon_uses_hidden_matrices_and_auxiliary_readout():
    network = SoftmaxRegressor(4, 32, 4, .05, 7)
    optimizer = optimizer_for(network, dict(name="muon", lr=.01, aux_lr=.001))
    groups = optimizer.param_groups
    assert len(groups) == 2
    assert groups[0]["use_muon"] and not groups[1]["use_muon"]
    assert set(groups[0]["params"]) == {network.query.weight, network.key.weight,
                                        network.value.weight, network.output.weight}
    assert set(groups[1]["params"]) == {network.read_in.weight, network.read_out.weight}
    prompt, target, _ = prompts(8, 3, 4, 88, "cpu")
    (.5 * (network(prompt) - target).square().mean()).backward()
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in network.parameters())


@pytest.mark.parametrize("algorithm,rate", [("sgd", .01), ("adam", .001), ("muon", .01)])
def test_resume_matches_uninterrupted(tmp_path, monkeypatch, algorithm, rate):
    config = small_config()
    config["optimizer"] = dict(name=algorithm, lr=rate)
    if algorithm == "muon":
        config["optimizer"]["aux_lr"] = .001
    allocation = dict(coordinator_pid=os.getpid(), cpu_set=list(os.sched_getaffinity(0)), gpus=0)
    monkeypatch.setenv("ICL_ARTIFACT_ROOT", str(tmp_path / "full"))
    full = run(config, allocation)
    monkeypatch.setenv("ICL_ARTIFACT_ROOT", str(tmp_path / "resume"))
    partial = run(config, allocation, stop_after=2)
    assert not (partial / "summary.json").exists()
    resumed = run(config, allocation, stop_after=2)
    a = torch.load(full / "latest.pt", weights_only=False)
    b = torch.load(resumed / "latest.pt", weights_only=False)
    assert a["step"] == b["step"] == config["steps"]
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], atol=0, rtol=0)
