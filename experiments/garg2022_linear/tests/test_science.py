from dataclasses import replace

import numpy as np
import pytest
import torch

from icl.baselines import predict
from icl.config import Config
from icl.evaluate import summarize
from icl.io import load_checkpoint
from icl.model import InContextTransformer
from icl.tasks import evaluate_function, sample_prompt, shift_prompt, variance
from icl.train import train


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def test_predictions_cannot_see_own_labels_or_future():
    torch.manual_seed(42)
    model = InContextTransformer(5, 11, 'tiny').eval()
    xs, ys, _ = sample_prompt('linear', 2, 11, 5, 'cpu', generator())
    changed_xs, changed_ys = xs.clone(), ys.clone()
    changed_xs[:, 6:] = 100 * torch.randn_like(xs[:, 6:])
    changed_ys[:, 5:] = 100 * torch.randn_like(ys[:, 5:])
    with torch.no_grad():
        initial = model(xs, ys)
        perturbed = model(changed_xs, changed_ys)
        prefix = model(xs[:, :6], ys[:, :6])
    torch.testing.assert_close(initial[:, :6], perturbed[:, :6], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(initial[:, :6], prefix, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(initial[:, 6:], perturbed[:, 6:])


def test_query_gradient_has_no_label_leakage():
    model = InContextTransformer(5, 11, 'tiny')
    xs, ys, _ = sample_prompt('linear', 1, 11, 5, 'cpu', generator())
    xs.requires_grad_()
    ys.requires_grad_()
    dx, dy = torch.autograd.grad(model(xs, ys)[:, 5].sum(), (xs, ys))
    assert dx[:, 6:].abs().max() == 0
    assert dy[:, 5:].abs().max() == 0
    assert dx[:, 5].abs().sum() > 0
    assert dy[:, :5].abs().sum() > 0


def test_curriculum_matches_appendix():
    config = Config()
    assert config.stage(0) == (5, 11)
    assert config.stage(1999) == (5, 11)
    assert config.stage(2000) == (6, 13)
    assert config.stage(30_000) == (20, 41)
    assert config.stage(499_999) == (20, 41)
    assert replace(config, task='relu').stage(0) == (5, 26)
    assert replace(config, task='tree').stage(30_000) == (20, 101)


@pytest.mark.parametrize('task', ['linear', 'sparse', 'relu', 'tree'])
def test_label_population_second_moments(task):
    xs, ys, f = sample_prompt(task, 10_000, 2, 20, 'cpu', generator(123))
    assert ys.square().mean().item() == pytest.approx(variance(task, 20), rel=0.07)
    if task == 'sparse':
        assert (f['w'] != 0).sum(1).eq(3).all()


def test_sparse_support_respects_curriculum():
    xs, ys, f = sample_prompt('sparse', 100, 11, 20, 'cpu', generator(), active=5)
    assert not xs[..., 5:].any()
    assert not f['w'][:, 5:].any()
    torch.testing.assert_close(ys, torch.einsum('bnd,bd->bn', xs, f['w']))


def test_tree_traversal_with_known_leaves_and_zero_threshold():
    xs = torch.tensor([[[-1., -1.], [-1., 1.], [1., -1.], [1., 1.], [0., 0.]]])
    f = {'coordinates': torch.tensor([[0, 1, 1]]), 'leaves': torch.tensor([[10., 20., 30., 40.]])}
    torch.testing.assert_close(evaluate_function('tree', xs, f), torch.tensor([[10., 20., 30., 40., 10.]]))


def test_least_squares_attains_theoretical_bayes_error():
    # Under k<d, expected normalized error is 1-k/d; under k>=d it is 0.
    for k in (0, 5, 10, 20):
        xs, ys, _ = sample_prompt('linear', 4000, k + 1, 10, 'cpu', generator(k))
        error = (predict('least_squares', xs, ys) - ys[:, -1]).square().mean() / 10
        assert error.item() == pytest.approx(max(0, 1 - k / 10), abs=0.045)


def test_baselines_do_not_see_query_label():
    xs, ys, _ = sample_prompt('linear', 4, 11, 5, 'cpu', generator())
    changed = ys.clone()
    changed[:, -1] += 100_000
    for name in ('least_squares', 'averaging', 'knn', 'lasso', 'tree', 'tree_sign'):
        torch.testing.assert_close(predict(name, xs, ys), predict(name, xs, changed))


def test_degenerate_and_repeated_inputs_have_stable_least_squares():
    xs, ys, f = sample_prompt('linear', 8, 7, 10, 'cpu', generator())
    xs, ys, _ = shift_prompt(xs, f, 'repeat', generator(1))
    torch.testing.assert_close(predict('least_squares', xs, ys), ys[:, -1], atol=1e-5, rtol=1e-5)
    zeros = torch.zeros_like(xs)
    assert predict('least_squares', zeros, torch.ones_like(ys)).eq(0).all()


def test_orthogonal_queries_and_subspace_rank():
    xs, ys, f = sample_prompt('linear', 32, 6, 10, 'cpu', generator())
    ox, oy, _ = shift_prompt(xs, f, 'orthogonal', generator(4))
    torch.testing.assert_close((ox[:, :-1] * ox[:, -1:]).sum(-1), torch.zeros(32, 5), atol=5e-6, rtol=0)
    assert predict('least_squares', ox, oy).abs().max() < 5e-6
    sx, _, _ = shift_prompt(xs, f, 'subspace', generator(3))
    assert torch.linalg.matrix_rank(sx, atol=1e-5).eq(5).all()


def test_bootstrap_is_reproducible_and_brackets_mean():
    data = np.arange(100)
    a = summarize(data, 1000, 9)
    assert a == summarize(data, 1000, 9)
    assert a['ci90_low'] < a['mean'] < a['ci90_high']


def test_resume_reproduces_uninterrupted_training(tmp_path):
    config = Config(dimension=5, size='tiny', steps=8, batch_size=4,
                    curriculum=False, log_every=4, save_every=4)
    full, split = tmp_path / 'full', tmp_path / 'split'
    assert train(config, full, device='cpu', threads=1)
    assert not train(config, split, device='cpu', stop_after=4, threads=1)
    assert train(config, split, device='cpu', resume=True, threads=1)
    a, b = load_checkpoint(full / 'checkpoint_latest.pt'), load_checkpoint(split / 'checkpoint_latest.pt')
    assert a['step'] == b['step'] == 8
    for name in a['model']:
        torch.testing.assert_close(a['model'][name], b['model'][name], atol=0, rtol=0)
    assert torch.equal(a['data_rng'], b['data_rng'])
    with pytest.raises(FileExistsError):
        train(config, full, device='cpu', threads=1)


def test_small_training_reduces_held_out_error(tmp_path):
    config = Config(dimension=5, size='tiny', steps=2000, batch_size=64,
                    curriculum=False, learning_rate=0.0001, log_every=1000, save_every=2000)
    torch.manual_seed(config.seed)
    model = InContextTransformer(config.dimension, config.points, config.size)
    xs, ys, _ = sample_prompt('linear', 128, 11, 5, 'cpu', generator(999))
    with torch.no_grad():
        before = (model(xs, ys)[:, -1] - ys[:, -1]).square().mean()
    train(config, tmp_path, device='cpu', threads=1)
    model.load_state_dict(load_checkpoint(tmp_path / 'checkpoint_latest.pt')['model'])
    with torch.no_grad():
        after = (model(xs, ys)[:, -1] - ys[:, -1]).square().mean()
    assert after < 0.8 * before, (before.item(), after.item())


def test_failed_plot_does_not_mark_evaluation_complete(tmp_path, monkeypatch):
    import icl.evaluate as evaluation
    config = Config(dimension=5, size='tiny')
    model = InContextTransformer(config.dimension, config.points, config.size)
    checkpoint = tmp_path / 'checkpoint.pt'
    from dataclasses import asdict
    torch.save({'config': asdict(config), 'model': model.state_dict(), 'step': 0}, checkpoint)

    def fail_plot(*args):
        raise OSError('Simulated full disk while saving plot')

    monkeypatch.setattr(evaluation, 'plot_curve', fail_plot)
    with pytest.raises(OSError, match='Simulated full disk'):
        evaluation.evaluate(checkpoint, tmp_path / 'evaluation', device='cpu', prompts=8,
                            contexts=[0], baselines=[], bootstrap=10)
    assert not (tmp_path / 'evaluation' / 'iid.json').exists()


def test_completed_pipeline_rejects_changed_configuration(tmp_path):
    from dataclasses import asdict
    from icl.run_linear import run
    config = Config()
    config_file = tmp_path / 'requested.json'
    config.write(config_file)
    run_dir = tmp_path / 'results' / 'training'
    run_dir.mkdir(parents=True)
    torch.save({'config': asdict(replace(config, seed=1)), 'step': 500_000},
               run_dir / 'checkpoint_latest.pt')
    with pytest.raises(ValueError, match='configuration differs'):
        run(tmp_path / 'results', config_file, device='cpu')
