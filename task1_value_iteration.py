"""MH6832 Task 1: exact value iteration for the finite wealth MDP.

Run from this directory:
    python task1_value_iteration.py --config task1_config.json

All modelling choices live in the JSON configuration. No price history or
random sampling is used by value iteration. Dollar investments are fixed
amounts, not portfolio weights. Comments explain the assignment conventions.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Model:
    grid: np.ndarray
    x0_index: int
    names: list[str]
    amounts: np.ndarray
    feasible: np.ndarray  # [action, state]
    reward: np.ndarray  # E[U(Y)] including the last trade
    transition: np.ndarray  # [action, state, next nonterminal state]
    low: np.ndarray  # one-step lower exit probabilities
    high: np.ndarray  # one-step upper exit probabilities
    mean_profit: np.ndarray
    variance_profit: np.ndarray
    gamma: float
    alpha: float
    tolerance: float


def stock_vector(value, d: int, name: str) -> np.ndarray:
    """Allow a shared return or an explicit return for each stock."""
    result = np.asarray(value, dtype=float)
    if result.ndim == 0:
        result = np.full(d, float(result))
    if result.shape != (d,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite and have length {d}.")
    return result


def build_model(config: dict) -> Model:
    """Enumerate the known independent stock-return law exactly (2**d outcomes)."""
    market = config["market"]
    p = np.asarray(market["up_probabilities"], dtype=float)
    if p.ndim != 1 or len(p) < 10 or not np.isfinite(p).all():
        raise ValueError("At least 10 finite stock up probabilities are required.")
    d = len(p)
    if np.any((p <= 0) | (p >= 1)) or len(np.unique(p)) != d:
        raise ValueError("Up probabilities must be pairwise distinct and in (0, 1).")
    up = stock_vector(market["up_returns"], d, "up_returns")
    down = stock_vector(market["down_returns"], d, "down_returns")
    if np.any(up <= 0) or np.any((down <= -1) | (down >= 0)):
        raise ValueError("Require up_returns > 0 and -1 < down_returns < 0.")

    wealth = config["wealth"]
    lower, initial, upper = (float(wealth[k]) for k in ("L", "x0", "H"))
    if not (0 < lower < initial < upper < math.inf):
        raise ValueError("Require 0 < L < x0 < H, all finite.")
    if ("grid" in wealth) == ("step" in wealth):
        raise ValueError("Specify exactly one of wealth.grid or wealth.step.")
    if "grid" in wealth:
        grid = np.asarray(wealth["grid"], dtype=float)
    else:
        step = float(wealth["step"])
        if not (0 < step < math.inf):
            raise ValueError("Grid step must be positive and finite.")
        count = (upper - lower) / step
        if not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-10):
            raise ValueError("For a uniform grid, (H-L)/step must be an integer.")
        grid = lower + step * np.arange(round(count))
    if (grid.ndim != 1 or len(grid) == 0 or not np.isfinite(grid).all()
            or grid[0] != lower or np.any(np.diff(grid) <= 0)
            or grid[-1] >= upper):
        raise ValueError("Require a strictly increasing finite grid starting at L, below H.")
    # Absorb only machine roundoff; this is not an economic rounding rule.
    roundoff = 64 * np.finfo(float).eps * max(1.0, upper)
    if np.min(np.diff(np.append(grid, upper))) <= 2 * roundoff:
        raise ValueError("Grid points are too close for floating-point projection.")
    initial_matches = np.flatnonzero(np.abs(grid - initial) <= roundoff)
    if len(initial_matches) != 1:
        raise ValueError("x0 must be a member of the wealth grid.")
    x0_index = int(initial_matches[0])

    portfolios = config["portfolios"]
    names = [str(item["name"]) for item in portfolios]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Supply at least two portfolios with distinct names.")
    amounts = np.asarray([item["amounts"] for item in portfolios], dtype=float)
    if (amounts.shape != (len(names), d) or not np.isfinite(amounts).all()
            or np.any(amounts < 0) or np.any(amounts.sum(axis=1) <= 0)):
        raise ValueError("Each portfolio needs d nonnegative investments, not all zero.")
    budgets = amounts.sum(axis=1)
    feasible = budgets[:, None] <= grid[None, :] + roundoff
    if np.min(budgets) > lower + roundoff:
        raise ValueError("At least one portfolio must be affordable at L.")

    stock_mean = p * up + (1 - p) * down
    stock_variance = p * (1 - p) * (up - down) ** 2
    mean_profit = amounts @ stock_mean
    variance_profit = (amounts ** 2) @ stock_variance
    at_initial = np.flatnonzero(feasible[:, x0_index])
    if not any(mean_profit[a] > mean_profit[b]
               and variance_profit[a] > variance_profit[b]
               for a in at_initial for b in at_initial):
        raise ValueError("Need a strict mean/variance trade-off among portfolios feasible at x0.")

    gamma, alpha, tolerance = (float(config[k]) for k in ("gamma", "alpha", "tolerance"))
    if not (0 < gamma < 1 and 0 < alpha < math.inf and 0 < tolerance < math.inf):
        raise ValueError("Require gamma in (0,1), alpha > 0, tolerance > 0, all finite.")

    is_up = np.asarray(list(itertools.product((False, True), repeat=d)))
    probability = np.prod(np.where(is_up, p, 1 - p), axis=1)
    if not np.isclose(probability.sum(), 1, rtol=0, atol=1e-12):
        raise ArithmeticError("Enumerated probabilities do not sum to one.")
    returns = np.where(is_up, up, down)
    m, n_actions = len(grid), len(names)
    reward = np.zeros((n_actions, m))
    transition = np.zeros((n_actions, m, m))
    low, high = np.zeros((n_actions, m)), np.zeros((n_actions, m))
    boundaries = np.append(grid, upper)
    for action in range(n_actions):
        profits = returns @ amounts[action]
        for state in np.flatnonzero(feasible[action]):
            y = grid[state] + profits
            # Reward uses original wealth Y, including when this trade exits.
            reward[action, state] = probability @ (-np.expm1(-alpha * y))
            # Snap near an exact grid boundary solely to correct binary roundoff.
            right = np.searchsorted(boundaries, y)
            left_candidate = boundaries[np.clip(right - 1, 0, m)]
            right_candidate = boundaries[np.clip(right, 0, m)]
            nearest = np.where(np.abs(y - left_candidate) <= np.abs(y - right_candidate),
                               left_candidate, right_candidate)
            projected_y = np.where(np.abs(y - nearest) <= roundoff, nearest, y)
            is_low, is_high = projected_y < lower, projected_y >= upper
            continues = ~(is_low | is_high)
            low[action, state] = probability[is_low].sum()
            high[action, state] = probability[is_high].sum()
            # Floor projection, not nearest-neighbour rounding. Residual is discarded.
            next_state = np.searchsorted(grid, projected_y[continues], side="right") - 1
            transition[action, state] = np.bincount(
                next_state, weights=probability[continues], minlength=m)

    totals = transition.sum(axis=2) + low + high
    if not np.allclose(totals[feasible], 1, rtol=0, atol=1e-12):
        raise ArithmeticError("Some feasible transition rows do not sum to one.")
    # Check reachability under the union of admissible transitions.
    reachable = {x0_index}
    pending = [x0_index]
    upper_reachable = False
    while pending:
        state = pending.pop()
        actions = np.flatnonzero(feasible[:, state])
        upper_reachable |= bool(np.any(high[actions, state] > 0))
        for successor in np.flatnonzero(np.any(transition[actions, state] > 0, axis=0)):
            if int(successor) not in reachable:
                reachable.add(int(successor))
                pending.append(int(successor))
    if not upper_reachable:
        raise ValueError("High is unreachable from x0 under every admissible policy.")
    return Model(grid, x0_index, names, amounts, feasible, reward, transition,
                 low, high, mean_profit, variance_profit, gamma, alpha, tolerance)


def bellman(model: Model, value: np.ndarray) -> np.ndarray:
    """Terminal continuation values are zero, so only G appears in this matrix."""
    q = model.reward + model.gamma * (model.transition @ value)
    return np.where(model.feasible, q, -np.inf)


def value_iteration(model: Model) -> dict:
    value = np.zeros(len(model.grid))  # Assignment requires v_0 = 0.
    history = [(0, 0.0, None)]
    # Rewards lie in [0,1]; contraction gives delta_k <= gamma**(k-1).
    max_sweeps = max(1, math.ceil(math.log(model.tolerance) / math.log(model.gamma)) + 2)
    for sweep in range(1, max_sweeps + 1):
        updated = bellman(model, value).max(axis=0)  # synchronous full sweep
        delta = float(np.max(np.abs(updated - value)))
        value = updated
        history.append((sweep, float(value[model.x0_index]), delta))
        if delta <= model.tolerance:
            break
    else:
        raise RuntimeError("Contraction bound exhausted; inspect numerical precision/tolerance.")
    final_q = bellman(model, value)
    # Deterministic tie rule: first maximum in the configuration's menu order.
    policy = final_q.argmax(axis=0)
    residual = float(np.max(np.abs(final_q.max(axis=0) - value)))
    return {"value": value, "policy": policy, "history": history,
            "residual": residual, "error_bound": residual / (1 - model.gamma)}


def episode_diagnostics(model: Model, greedy: np.ndarray) -> dict:
    """Exact pilot for episode lengths, requiring no seed or simulation budget.

    These fixed-policy linear solves are diagnostics, not policy iteration.
    All-down weeks strictly decrease the finite grid, ensuring eventual exit.
    """
    budgets = model.amounts.sum(axis=1)[:, None]
    policies = {
        "smallest_feasible_budget": np.where(model.feasible, budgets, np.inf).argmin(axis=0),
        "largest_feasible_budget": np.where(model.feasible, budgets, -np.inf).argmax(axis=0),
        "value_iteration_greedy": greedy,
    }
    states = np.arange(len(model.grid))
    identity = np.eye(len(model.grid))
    results = {}
    for name, policy in policies.items():
        transition = model.transition[policy, states]
        rhs = np.column_stack((np.ones(len(states)), model.low[policy, states],
                               model.high[policy, states]))
        absorption = np.linalg.solve(identity - transition, rhs)
        value = np.linalg.solve(identity - model.gamma * transition,
                                model.reward[policy, states])
        weeks, lower, upper = absorption[model.x0_index]
        results[name] = {"mean_exit_weeks_x0": float(weeks),
                         "lower_exit_probability_x0": float(lower),
                         "upper_exit_probability_x0": float(upper),
                         "discounted_value_x0": float(value[model.x0_index])}
    return results


def save_results(model: Model, result: dict, config: dict, output: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")  # Runs on machines without a graphical desktop.
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    initial = model.x0_index
    chosen = int(result["policy"][initial])
    summary = {
        "config": config,
        "sweeps": len(result["history"]) - 1,
        "final_value_x0": float(result["value"][initial]),
        "greedy_portfolio_x0": model.names[chosen],
        "greedy_amounts_x0": model.amounts[chosen].tolist(),
        "last_sweep_difference": result["history"][-1][2],
        "bellman_residual": result["residual"],
        "sup_norm_value_error_bound": result["error_bound"],
        "tie_rule": "First maximum in portfolio menu order (numpy.argmax).",
        "high_reachable_from_x0": True,
        "portfolios": [{"name": name, "budget": float(model.amounts[i].sum()),
                        "mean_weekly_profit": float(model.mean_profit[i]),
                        "variance_weekly_profit": float(model.variance_profit[i])}
                       for i, name in enumerate(model.names)],
        "versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    (output / "task1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "task1_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sweep", "value_x0", "max_sweep_difference"])
        writer.writerows(result["history"])
    with (output / "task1_values.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["wealth", "value", "greedy_portfolio"])
        writer.writerows((float(x), float(v), model.names[int(a)]) for x, v, a in
                         zip(model.grid, result["value"], result["policy"]))

    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    ax.plot([h[0] for h in result["history"]], [h[1] for h in result["history"]], lw=1.8)
    ax.set(xlabel="Sweep k", ylabel=r"$v_k(x_0)$", title="Task 1: Value iteration")
    ax.grid(alpha=0.25)
    caption = (f"Final v(x0) = {summary['final_value_x0']:.8f}; "
               f"greedy portfolio: {model.names[chosen]}\n"
               f"x0 = {model.grid[initial]:g}, gamma = {model.gamma:g}, "
               f"alpha = {model.alpha:g}, eta = {model.tolerance:g}")
    fig.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(output / "value_iteration.pdf", bbox_inches="tight")
    fig.savefig(output / "value_iteration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="JSON market/MDP parameters")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/task1"))
    parser.add_argument("--diagnostics", action="store_true",
                        help="Also compute exact fixed-policy exit-time diagnostics")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        model = build_model(config)
        result = value_iteration(model)
        summary = save_results(model, result, config, args.output_dir)
        if args.diagnostics:
            diagnostics = episode_diagnostics(model, result["policy"])
            (args.output_dir / "task1_diagnostics.json").write_text(
                json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    except (ValueError, KeyError, OSError, ArithmeticError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Sweeps: {summary['sweeps']}")
    print(f"v(x0): {summary['final_value_x0']:.10f}")
    print(f"Greedy portfolio at x0: {summary['greedy_portfolio_x0']}")
    print(f"Last sweep difference: {summary['last_sweep_difference']:.3e}")
    print(f"Bellman residual: {summary['bellman_residual']:.3e}")
    print(f"Sup-norm value error bound: {summary['sup_norm_value_error_bound']:.3e}")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
