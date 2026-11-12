"""Task-specific estimators; every fit uses context pairs only."""
import math
import numpy as np
import torch


def predict(name, xs, ys, *, nn_steps=5000, seed=0):
    b, n, d = xs.shape
    k = n - 1
    if k == 0:
        return torch.zeros(b, device=xs.device, dtype=xs.dtype)
    context, query, targets = xs[:, :-1], xs[:, -1], ys[:, :-1]
    if name == "least_squares":
        # Double precision/SVD handles both rank deficiency and k=d reliably.
        weights = torch.linalg.lstsq(context.double().cpu(), targets.double().cpu().unsqueeze(-1),
                                    driver="gelsd").solution.squeeze(-1).to(xs.device)
        return (weights * query.double()).sum(-1).to(xs.dtype)
    if name == "averaging":
        return ((context * targets.unsqueeze(-1)).mean(1) * query).sum(-1)
    if name == "knn":
        nearest = ((context - query.unsqueeze(1))**2).sum(-1).topk(min(3, k), largest=False).indices
        return targets.gather(1, nearest).mean(1)
    if name in ("nn_adam", "nn_adam_linear"):
        return fit_neural_network(context, targets, query, nn_steps,
                                  0.05 if name.endswith("linear") else 0.005, seed)
    x_np, y_np, q_np = context.cpu().numpy(), targets.cpu().numpy(), query.cpu().numpy()
    answers = []
    for x, y, q in zip(x_np, y_np, q_np):
        if name == "lasso":
            from sklearn.linear_model import Lasso
            estimator = Lasso(alpha=0.01, fit_intercept=False, max_iter=100_000, tol=1e-6)
        elif name in ("tree", "tree_sign"):
            from sklearn.tree import DecisionTreeRegressor
            estimator = DecisionTreeRegressor(max_depth=4 if name.endswith("sign") else 2, random_state=seed)
        elif name in ("xgboost", "xgboost_sign"):
            from xgboost import XGBRegressor
            estimator = XGBRegressor(n_estimators=50, max_depth=4, learning_rate=0.1,
                                     n_jobs=1, random_state=seed, objective="reg:squarederror")
        else:
            raise ValueError(f"Unknown baseline: {name}")
        if name.endswith("_sign"):
            x, q = np.sign(x), np.sign(q)
        estimator.fit(x, y)
        answers.append(float(estimator.predict(q[None])[0]))
    return torch.tensor(answers, device=xs.device, dtype=xs.dtype)


def fit_neural_network(xs, ys, query, steps, lr, seed):
    """Independent width-100 bias-free networks, batched across held-out tasks."""
    if steps < 1:
        raise ValueError("NN optimization steps must be positive")
    b, k, d = xs.shape
    g = torch.Generator(device=xs.device).manual_seed(seed)
    # Initialization is unspecified in the paper; use PyTorch Linear's bounds.
    w1 = torch.nn.Parameter((torch.rand(b, d, 100, device=xs.device, generator=g) * 2 - 1) / math.sqrt(d))
    w2 = torch.nn.Parameter((torch.rand(b, 100, device=xs.device, generator=g) * 2 - 1) / 10)
    optimizer = torch.optim.Adam([w1, w2], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            # Same mini-batch indices for independent tasks; no shared parameters.
            indices = torch.randperm(k, device=xs.device, generator=g)[:min(10, k)]
            values = (torch.relu(torch.bmm(xs[:, indices], w1)) * w2[:, None]).sum(-1)
            # Sum over tasks preserves each task's independent gradient magnitude.
            loss = (values - ys[:, indices]).square().mean(1).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return (torch.relu(torch.bmm(query[:, None], w1)) * w2[:, None]).sum(-1).squeeze(1).detach()


def default_baselines(task):
    return {
        "linear": ["least_squares", "knn", "averaging"],
        "sparse": ["least_squares", "averaging", "lasso"],
        "relu": ["least_squares", "knn", "nn_adam"],
        "tree": ["knn", "tree", "tree_sign", "xgboost", "xgboost_sign"],
    }[task]
