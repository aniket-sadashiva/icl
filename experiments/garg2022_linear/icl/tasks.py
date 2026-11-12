"""Synthetic function distributions and distribution shifts from the paper."""
import math
import torch


def sample_function(task, batch, dimension, device, generator, *, active=None, sparsity=3, hidden=100, depth=4):
    active = dimension if active is None else active
    if task in ("linear", "sparse"):
        w = torch.randn(batch, dimension, device=device, generator=generator)
        if task == "sparse":
            if sparsity > active:
                raise ValueError("Sparsity exceeds active coordinates")
            order = torch.rand(batch, active, device=device, generator=generator).argsort(dim=-1)[:, :sparsity]
            mask = torch.zeros_like(w).scatter_(1, order, 1)
            w = w * mask
        return {"w": w}
    if task == "relu":
        return {"w1": torch.randn(batch, dimension, hidden, device=device, generator=generator),
                "w2": torch.randn(batch, hidden, device=device, generator=generator) * math.sqrt(2 / hidden)}
    if task == "tree":
        return {"coordinates": torch.randint(dimension, (batch, 2**depth - 1), device=device, generator=generator),
                "leaves": torch.randn(batch, 2**depth, device=device, generator=generator)}
    raise ValueError(f"Unknown task: {task}")


def evaluate_function(task, xs, function):
    if task in ("linear", "sparse"):
        return torch.einsum("bnd,bd->bn", xs, function["w"])
    if task == "relu":
        return torch.einsum("bnh,bh->bn", torch.relu(torch.bmm(xs, function["w1"])), function["w2"])
    if task == "tree":
        b, n, _ = xs.shape
        node = torch.zeros(b, n, dtype=torch.long, device=xs.device)
        depth = int(math.log2(function["leaves"].shape[1]))
        for _ in range(depth):
            coordinate = function["coordinates"].gather(1, node)
            go_right = xs.gather(2, coordinate.unsqueeze(-1)).squeeze(-1) > 0
            node = 2 * node + 1 + go_right.long()
        return function["leaves"].gather(1, node - (2**depth - 1))
    raise ValueError(f"Unknown task: {task}")


def sample_prompt(task, batch, points, dimension, device, generator, *, active=None, function=None, sparsity=3, hidden=100, depth=4):
    active = dimension if active is None else active
    xs = torch.randn(batch, points, dimension, device=device, generator=generator)
    xs[..., active:] = 0
    if function is None:
        function = sample_function(task, batch, dimension, device, generator, active=active,
                                   sparsity=sparsity, hidden=hidden, depth=depth)
    return xs, evaluate_function(task, xs, function), function


def variance(task, dimension, sparsity=3):
    # Population variance of labels, including the randomness over functions.
    return 1.0 if task == "tree" else float(sparsity if task == "sparse" else dimension)


SHIFTS = ("iid", "skewed", "subspace", "noisy", "orthants", "orthogonal", "repeat",
          "scale_x:0.333333333333", "scale_x:0.5", "scale_x:2", "scale_x:3",
          "scale_w:0.333333333333", "scale_w:0.5", "scale_w:2", "scale_w:3")


def shift_prompt(xs, function, shift, generator):
    """Modify inputs/weights; return context labels and separately scored targets.

    Only the last input is the query. Noisy regression scores against an
    independently noisy query output, as in the paper's 'each prompt output'.
    """
    b, n, d = xs.shape
    if shift.startswith("scale_x:"):
        xs = xs * float(shift.split(":")[1])
    elif shift.startswith("scale_w:"):
        function = {"w": function["w"] * float(shift.split(":")[1])}
    elif shift in ("skewed", "subspace"):
        q, _ = torch.linalg.qr(torch.randn(b, d, d, device=xs.device, generator=generator))
        spectrum = torch.arange(1, d + 1, device=xs.device, dtype=xs.dtype).reciprocal()
        if shift == "subspace":
            spectrum = (torch.arange(d, device=xs.device) < max(1, d // 2)).to(xs.dtype)
        spectrum = spectrum * math.sqrt(d) / spectrum.norm()
        xs = torch.bmm(xs * spectrum, q.transpose(1, 2))
    elif shift == "orthants":
        signs = 2 * torch.randint(2, (b, 1, d), device=xs.device, generator=generator) - 1
        xs = xs.clone()
        xs[:, :-1] = xs[:, :-1].abs() * signs
    elif shift == "orthogonal":
        k = n - 1
        if k >= d:
            raise ValueError("Orthogonal queries require fewer than d examples")
        xs = xs.clone()
        if k:
            q, _ = torch.linalg.qr(xs[:, :-1].transpose(1, 2), mode="reduced")
            query = xs[:, -1:]
            query = query - torch.bmm(torch.bmm(query, q), q.transpose(1, 2))
            xs[:, -1:] = query * math.sqrt(d / (d - k))
    elif shift == "repeat":
        if n > 1:
            xs = xs.clone()
            which = torch.randint(n - 1, (b,), device=xs.device, generator=generator)
            xs[:, -1] = xs[torch.arange(b, device=xs.device), which]
    elif shift not in ("iid", "noisy"):
        raise ValueError(f"Unknown shift: {shift}")
    ys = evaluate_function("linear", xs, function)
    if shift == "noisy":
        ys = ys + torch.randn(ys.shape, device=ys.device, generator=generator) * math.sqrt(d / 20)
    return xs, ys, function


def shift_normalizer(shift, dimension):
    # Figure 9 rescales the loss as well as the inputs/weights.
    if shift.startswith(("scale_x:", "scale_w:")):
        return dimension * float(shift.split(":")[1])**2
    return float(dimension)
