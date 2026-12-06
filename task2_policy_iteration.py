"""MH6832 Task 2: policy iteration under the known market law.

The market model is shared with Task 1. Task 2 starts from its own feasible
deterministic policy; value iteration is rerun only afterwards for comparison.
"""

from __future__ import annotations
import argparse
import csv
import json
import platform
import sys
from pathlib import Path
import numpy as np
from task1_value_iteration import Model, bellman, build_model, value_iteration


def validate_settings(model: Model, settings: dict) -> np.ndarray:
    """Validate user-approved settings and return indices for Table 1."""
    initial = settings["initial_portfolio"]
    if initial not in model.names:
        raise ValueError(f"Unknown initial portfolio: {initial}")
    action = model.names.index(initial)
    if not model.feasible[action].all():
        raise ValueError("The initial portfolio must be feasible at every grid state.")
    for key in ("evaluation_tolerance", "tie_tolerance", "comparison_tolerance"):
        value = float(settings[key])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive and finite.")
    wealth = np.asarray(settings["table_wealth"], dtype=float)
    if (wealth.ndim != 1 or len(wealth) < 2 or not np.isfinite(wealth).all()
            or len(np.unique(wealth)) != len(wealth)):
        raise ValueError("table_wealth needs at least two distinct finite wealth levels.")
    roundoff = 64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(model.grid))))
    indices = []
    for x in wealth:
        matches = np.flatnonzero(np.abs(model.grid - x) <= roundoff)
        if len(matches) != 1:
            raise ValueError(f"Table wealth {x:g} must belong to the nonterminal grid.")
        indices.append(int(matches[0]))
    return np.asarray(indices, dtype=int)


def evaluate_policy(model: Model, policy: np.ndarray, tolerance: float) -> tuple[np.ndarray, float]:
    """Solve (I-gamma*P_pi)v=r_pi, excluding zero-valued terminal states.

    r_pi includes utility on the exiting trade. P_pi contains transitions to
    nonterminal states only, so its row sums can be less than one. A direct
    solve still has floating-point error; check its equation residual.
    """
    policy = np.asarray(policy)
    states = np.arange(len(model.grid))
    if policy.shape != states.shape or policy.dtype.kind not in "iu":
        raise ValueError("A deterministic policy needs one integer action per grid state.")
    if np.any((policy < 0) | (policy >= len(model.names))):
        raise ValueError("Policy contains an action outside the portfolio menu.")
    if not model.feasible[policy, states].all():
        raise ValueError("Policy contains an unaffordable action.")
    transition = model.transition[policy, states]
    reward = model.reward[policy, states]
    value = np.linalg.solve(np.eye(len(states)) - model.gamma * transition, reward)
    residual = float(np.max(np.abs(reward + model.gamma * (transition @ value) - value)))
    if not np.isfinite(value).all() or residual > tolerance:
        raise ArithmeticError(f"Policy evaluation residual {residual:.3e} exceeds {tolerance:.3e}.")
    return value, residual


def improve_policy(model: Model, value: np.ndarray, policy: np.ndarray,
                   tie_tolerance: float) -> tuple[np.ndarray, float]:
    """Keep the current action if numerically tied; otherwise use menu order."""
    q = bellman(model, value)
    best = q.max(axis=0)
    candidates = q >= best[None, :] - tie_tolerance
    improved = candidates.argmax(axis=0)
    states = np.arange(len(model.grid))
    keep_current = candidates[policy, states]
    improved[keep_current] = policy[keep_current]
    residual = float(np.max(np.abs(best - value)))
    return improved, residual


def policy_iteration(model: Model, settings: dict) -> dict:
    """Record pi_0, pi_1, ... with each policy's fully evaluated value.

    Stop only when the whole policy is unchanged, not when x0's action is
    unchanged. A repeated policy guard detects unexpected numerical cycles.
    """
    validate_settings(model, settings)
    policy = np.full(len(model.grid), model.names.index(settings["initial_portfolio"]), dtype=int)
    history, policies, values = [], [], []
    seen = set()
    while True:
        key = tuple(int(a) for a in policy)
        if key in seen:
            raise RuntimeError("Policy cycle detected; inspect numerical tolerances.")
        seen.add(key)
        value, evaluation_residual = evaluate_policy(model, policy, settings["evaluation_tolerance"])
        improved, optimality_residual = improve_policy(model, value, policy, settings["tie_tolerance"])
        changed = int(np.count_nonzero(improved != policy))
        history.append({"round": len(history), "value_x0": float(value[model.x0_index]),
                        "changed_states_to_next_policy": changed,
                        "evaluation_residual": evaluation_residual,
                        "optimality_residual": optimality_residual})
        policies.append(policy.copy())
        values.append(value.copy())
        if changed == 0:
            break
        policy = improved
    return {"value": value, "policy": policy, "history": history,
            "policies": policies, "values": values,
            "residual": optimality_residual,
            "error_bound": optimality_residual / (1 - model.gamma)}


def compare_task1(model: Model, result: dict, settings: dict) -> tuple[dict, dict]:
    """Recompute VI in memory with the same configuration, avoiding stale files."""
    vi = value_iteration(model)
    differences = np.abs(result["value"] - vi["value"])
    largest = int(differences.argmax())
    comparison = {
        "task1_sweeps": len(vi["history"]) - 1,
        "task1_value_x0": float(vi["value"][model.x0_index]),
        "absolute_value_difference_x0": float(differences[model.x0_index]),
        "max_absolute_value_difference": float(differences[largest]),
        "max_difference_wealth": float(model.grid[largest]),
        "comparison_tolerance": settings["comparison_tolerance"],
        "agreement_passed": bool(differences.max() <= settings["comparison_tolerance"]),
        "task1_value_error_bound": vi["error_bound"],
        "differing_portfolios": [],
    }
    q = bellman(model, result["value"])
    best = q.max(axis=0)
    for state in np.flatnonzero(result["policy"] != vi["policy"]):
        pi_action, vi_action = int(result["policy"][state]), int(vi["policy"][state])
        gap = float(best[state] - q[vi_action, state])
        if gap <= settings["tie_tolerance"]:
            reason = "Tie within the configured tie tolerance."
        elif gap <= 2 * model.gamma * (vi["error_bound"] + result["error_bound"]) + settings["tie_tolerance"]:
            reason = "Within value-iteration numerical accuracy; not an exact tie claim."
        else:
            reason = "Not explained by a tie or the estimated value accuracy."
        comparison["differing_portfolios"].append({
            "wealth": float(model.grid[state]), "task1_portfolio": model.names[vi_action],
            "task2_portfolio": model.names[pi_action], "task1_action_gap_under_task2_value": gap,
            "reason": reason})
    if not comparison["agreement_passed"]:
        raise ArithmeticError("Task 1 and Task 2 value differences exceed comparison_tolerance.")
    return vi, comparison


def write_csv(path: Path, columns: list[str], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def latex_escape(text: str) -> str:
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(char, char) for char in text)


def save_results(model: Model, result: dict, vi: dict, comparison: dict,
                 market_config: dict, settings: dict, output: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    history = result["history"]
    table_indices = validate_settings(model, settings)
    # If pi_0 is already stable, its first improvement is the same policy.
    first = result["policies"][min(1, len(result["policies"]) - 1)]
    table = [[float(model.grid[s]), model.names[int(result["policies"][0][s])],
              model.names[int(first[s])], model.names[int(result["policy"][s])]]
             for s in table_indices]
    final_action = int(result["policy"][model.x0_index])
    summary = {
        "market_config": market_config, "settings": settings,
        "evaluation_method": "numpy.linalg.solve: (I-gamma*P_pi)v = r_pi",
        "tie_rule": "Keep current if within tie_tolerance of maximum; otherwise first tied menu action.",
        "policy_evaluations": len(history), "successful_improvements": len(history) - 1,
        "policy_stable": history[-1]["changed_states_to_next_policy"] == 0,
        "initial_value_x0": history[0]["value_x0"],
        "final_value_x0": float(result["value"][model.x0_index]),
        "final_portfolio_x0": model.names[final_action],
        "final_amounts_x0": model.amounts[final_action].tolist(),
        "max_policy_evaluation_residual": max(row["evaluation_residual"] for row in history),
        "bellman_optimality_residual": result["residual"],
        "sup_norm_value_error_bound": result["error_bound"],
        "comparison_with_task1": comparison,
        "table1": [dict(zip(["wealth", "initial_portfolio", "after_first_improvement", "final_portfolio"], row))
                   for row in table],
        "versions": {"python": platform.python_version(), "python_executable": sys.executable,
                     "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    (output / "task2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    history_columns = list(history[0])
    write_csv(output / "task2_history.csv", history_columns,
              ([row[key] for key in history_columns] for row in history))
    write_csv(output / "task2_policy_history.csv", ["round", "wealth", "portfolio", "value"],
              ([j, float(x), model.names[int(policy[s])], float(value[s])]
               for j, (policy, value) in enumerate(zip(result["policies"], result["values"]))
               for s, x in enumerate(model.grid)))
    write_csv(output / "task2_values.csv",
              ["wealth", "value", "portfolio", "task1_value", "absolute_value_difference", "task1_portfolio"],
              ([float(x), float(result["value"][s]), model.names[int(result["policy"][s])],
                float(vi["value"][s]), float(abs(result["value"][s] - vi["value"][s])),
                model.names[int(vi["policy"][s])]] for s, x in enumerate(model.grid)))
    write_csv(output / "table1.csv",
              ["wealth", "initial_portfolio", "after_first_improvement", "final_portfolio"], table)
    latex = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Wealth & Initial portfolio & After first improvement & Final portfolio\\",
             r"\midrule"]
    for x, initial, improved, final in table:
        latex.append(f"{x:g} & {latex_escape(initial)} & {latex_escape(improved)} & {latex_escape(final)}" + r"\\")
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "table1.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    rounds = [row["round"] for row in history]
    ax.plot(rounds, [row["value_x0"] for row in history], marker="o", linewidth=1.8)
    ax.set(xlabel="Policy round j", ylabel=r"$v_{\pi_j}(x_0)$", title="Task 2: Policy iteration")
    ax.set_xticks(rounds)
    ax.grid(alpha=0.25)
    caption = (f"Initial: {settings['initial_portfolio']} at every state; "
               f"final v(x0) = {summary['final_value_x0']:.8f}; portfolio: {model.names[final_action]}\n"
               f"Policy evaluations: {len(history)}; successful improvements: {len(history)-1}")
    fig.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(output / "policy_iteration.pdf", bbox_inches="tight")
    fig.savefig(output / "policy_iteration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Shared market configuration from Task 1")
    parser.add_argument("--settings", type=Path, required=True, help="Task 2 algorithm settings")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/task2"))
    args = parser.parse_args()
    try:
        market_config = json.loads(args.config.read_text(encoding="utf-8"))
        settings = json.loads(args.settings.read_text(encoding="utf-8"))
        model = build_model(market_config)
        result = policy_iteration(model, settings)
        vi, comparison = compare_task1(model, result, settings)
        summary = save_results(model, result, vi, comparison, market_config, settings, args.output_dir)
    except (ValueError, KeyError, OSError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    for row in result["history"]:
        print(f"Round {row['round']}: v(x0)={row['value_x0']:.10f}, "
              f"changed states={row['changed_states_to_next_policy']}")
    print(f"Policy evaluations: {summary['policy_evaluations']}")
    print(f"Successful improvements: {summary['successful_improvements']}")
    print(f"v(x0): {summary['final_value_x0']:.10f}")
    print(f"Final portfolio at x0: {summary['final_portfolio_x0']}")
    print(f"Max policy evaluation residual: {summary['max_policy_evaluation_residual']:.3e}")
    print(f"Bellman optimality residual: {summary['bellman_optimality_residual']:.3e}")
    print(f"Max value difference vs Task 1: {comparison['max_absolute_value_difference']:.3e}")
    print(f"Differing portfolios vs Task 1: {len(comparison['differing_portfolios'])}")
    print(f"Agreement within {settings['comparison_tolerance']:.1e}: PASS")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
