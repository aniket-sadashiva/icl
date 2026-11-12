"""Write a factual comparison report from completed evaluation artifacts."""
import argparse
import json
from pathlib import Path


def report(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lines = ["# Independent linear-regression reproduction", "",
             "Source: [Garg et al., arXiv:2208.01066v3](https://arxiv.org/abs/2208.01066v3).",
             "Implementation was written from the paper and general framework documentation. The authors' repository and checkpoints were not accessed.", ""]
    status = root / 'suite_status.json'
    if status.exists():
        data = json.loads(status.read_text())
        lines += [f"Pipeline status: **{data['status']}**. {data.get('detail', '')}", ""]
    evaluations = sorted(root.glob('evaluations/step_*/iid.json'), key=lambda p: int(p.parent.name.split('_')[1]))
    if not evaluations:
        lines += ["No held-out evaluation has completed yet. Training and an implementation passing unit tests do not establish empirical reproduction.", ""]
    for path in evaluations:
        result = json.loads(path.read_text())
        rows = {row['context']: row['estimators'] for row in result['rows']}
        lines += [f"## Checkpoint at {result['checkpoint_step']:,} updates", "",
                  f"{result['rows'][0]['estimators']['transformer']['prompts']} fresh prompts per context length; 90% bootstrap confidence intervals.", "",
                  "| Context examples | Transformer error (90% CI) | Least squares | Paper error |",
                  "|---:|---:|---:|---:|"]
        for k, paper in [(0, None), (10, None), (20, 0.02), (40, 0.0006)]:
            if k not in rows:
                continue
            value = rows[k]['transformer']
            least = rows[k].get('least_squares', {}).get('mean')
            lines.append(f"| {k} | {value['mean']:.6g} ({value['ci90_low']:.6g}, {value['ci90_high']:.6g}) | {least:.6g} | {paper if paper is not None else '—'} |")
        if result['checkpoint_step'] < 500_000:
            lines += ["", "This checkpoint is preliminary and has not reached the paper's 500,000-update budget."]
        else:
            lines += ["", "This checkpoint reached the paper's update budget. The table reports observed differences; reaching the budget alone does not establish agreement with the paper."]
        lines.append('')
    final_dir = root / 'evaluations' / 'step_500000'
    shifts = sorted(p for p in final_dir.glob('*.json') if p.name != 'iid.json')
    if shifts:
        lines += ["## Distribution shifts", "", "| Shift | Context examples | Transformer error | Least squares error |", "|---|---:|---:|---:|"]
        for path in shifts:
            data = json.loads(path.read_text())
            row = data['rows'][-1]
            lines.append(f"| {data['shift']} | {row['context']} | {row['estimators']['transformer']['mean']:.6g} | {row['estimators']['least_squares']['mean']:.6g} |")
        lines.append('')
    lines += ["## Scope and assumptions", "",
              "The active experiment is one seed of the standard d=20 linear task (Figures 2–4 and linear distribution shifts in Appendix B). Capacity/dimension sweeps, finite-data ablations, three-seed variance studies, and other function families have not been run.", "",
              "The paper specifies architecture dimensions, training objective, optimizer, curriculum, and prompt distributions. GPT-2 details not explicitly stated in the paper are recorded in ../../PROTOCOL.md. This is an independent scientific implementation, not an exact reconstruction of an unpublished configuration.", "",
              "For isotropic noiseless linear regression, the expected minimum-norm least-squares error is max(1-k/d, 0). Errors are divided by d; scaled-input/weight experiments additionally divide by scale squared. Noisy-query targets include independent observation noise, contributing an irreducible normalized error of 1/20.", "",
              "All plots and numerical evaluation files are stored alongside the checkpoint-specific evaluations.", ""]
    (root / 'REPORT.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root')
    report(parser.parse_args().root)
