"""MH6832 Task 3: first-visit Monte Carlo control.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from task1_value_iteration import Model, build_model, stock_vector
from task2_policy_iteration import latex_escape, policy_iteration


@dataclass
class SampleMarket:
    """Deterministic outcomes of a trade, indexed by a sampled return pattern.

    This lookup contains no transition probabilities or expected rewards.
    It avoids recomputing identical arithmetic millions of times.
    """
    probabilities: np.ndarray
    next_state: list[list[int]]
    rewards: list[list[float]]
    actions: list[tuple[int, ...]]
    feasible_pairs: list[tuple[int, int]]
    m: int
    n_actions: int

    @classmethod
    def build(cls, model: Model, config: dict) -> SampleMarket:
        market = config["market"]
        p = np.asarray(market["up_probabilities"], dtype=float)
        d = len(p)
        up = stock_vector(market["up_returns"], d, "up_returns")
        down = stock_vector(market["down_returns"], d, "down_returns")
        bits = ((np.arange(2 ** d)[:, None] >> np.arange(d - 1, -1, -1)) & 1).astype(bool)
        returns = np.where(bits, up, down)
        m, n_actions = len(model.grid), len(model.names)
        next_state = np.full((m * n_actions, 2 ** d), -999, dtype=int)
        rewards = np.full((m * n_actions, 2 ** d), np.nan)
        lower, upper = float(config["wealth"]["L"]), float(config["wealth"]["H"])
        boundaries = np.append(model.grid, upper)
        roundoff = 64 * np.finfo(float).eps * max(1.0, upper)
        for a in range(n_actions):
            profit = returns @ model.amounts[a]
            for s in np.flatnonzero(model.feasible[a]):
                y = model.grid[s] + profit
                pair = int(s) * n_actions + a
                rewards[pair] = -np.expm1(-model.alpha * y)
                right = np.searchsorted(boundaries, y)
                left_candidate = boundaries[np.clip(right - 1, 0, m)]
                right_candidate = boundaries[np.clip(right, 0, m)]
                nearest = np.where(np.abs(y - left_candidate) <= np.abs(y - right_candidate),
                                   left_candidate, right_candidate)
                projected = np.where(np.abs(y - nearest) <= roundoff, nearest, y)
                low, high = projected < lower, projected >= upper
                following = np.searchsorted(model.grid, projected, side="right") - 1
                following[low] = m
                following[high] = m + 1
                next_state[pair] = following
        actions = [tuple(int(a) for a in np.flatnonzero(model.feasible[:, s])) for s in range(m)]
        pairs = [(s, a) for s in range(m) for a in actions[s]]
        return cls(p, next_state.tolist(), rewards.tolist(), actions, pairs, m, n_actions)


class ReturnStream:
    """Draw independent Bernoulli returns for every stock and every week.

    Buffering random draws reduces overhead. It does not draw next states
    from the known transition matrix. Separate RNG streams keep action
    randomization independent of this internal buffer size.
    """
    def __init__(self, p: np.ndarray, rng: np.random.Generator):
        self.p, self.rng = p, rng
        self.powers = 1 << np.arange(len(p) - 1, -1, -1)
        self.buffer = np.empty(0, dtype=int)
        self.position = 0

    def take(self) -> int:
        if self.position == len(self.buffer):
            up = self.rng.random((8192, len(self.p))) < self.p
            self.buffer = up @ self.powers
            self.position = 0
        outcome = int(self.buffer[self.position])
        self.position += 1
        return outcome


def random_streams(seed: int, sim: SampleMarket):
    stock_seed, action_seed = np.random.SeedSequence(seed).spawn(2)
    return ReturnStream(sim.probabilities, np.random.default_rng(stock_seed)), np.random.default_rng(action_seed)


def positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def validate_settings(model: Model, settings: dict) -> None:
    initial = settings["initial_portfolio"]
    if initial not in model.names or not model.feasible[model.names.index(initial)].all():
        raise ValueError("initial_portfolio must be feasible at every state.")
    if settings["tie_rule"] != "first_menu_maximum":
        raise ValueError("Only the fixed first_menu_maximum tie rule is supported.")
    if settings["exploring_start_distribution"] != "uniform_feasible_pairs":
        raise ValueError("Exploring starts must be uniform over all feasible state-action pairs.")
    budget = positive_integer(settings["training_episodes"], "training_episodes")
    checkpoints = settings["checkpoints"]
    if (not isinstance(checkpoints, list) or len(checkpoints) < 3
            or any(positive_integer(n, "checkpoint") > budget for n in checkpoints)
            or checkpoints != sorted(set(checkpoints)) or checkpoints[-1] != budget):
        raise ValueError("Need at least three increasing checkpoints, ending at training_episodes.")
    runs = settings["runs"]
    if len(runs) != 3 or len({run["name"] for run in runs}) != 3:
        raise ValueError("Need three independently named training runs.")
    if any(not run["name"].replace("_", "").isalnum() for run in runs):
        raise ValueError("Run names may contain only letters, digits, and underscores.")
    methods = [run["method"] for run in runs]
    if methods.count("exploring_starts") != 1 or methods.count("epsilon_greedy") != 2:
        raise ValueError("Need one exploring-starts and two epsilon-greedy runs.")
    exploration = []
    training_seeds = []
    for run in runs:
        seed = run["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Seeds must be nonnegative integers.")
        training_seeds.append(seed)
        if run["method"] == "epsilon_greedy":
            epsilon = float(run["epsilon"])
            if not 0 < epsilon < 1:
                raise ValueError("Fixed exploration rates must lie in (0,1).")
            exploration.append(epsilon)
    if len(set(exploration)) != 2 or len(set(training_seeds)) != 3:
        raise ValueError("Use distinct exploration rates and training seeds.")
    test = settings["test"]
    positive_integer(test["episodes"], "test.episodes")
    tests = test["policies"]
    if len(tests) != 2 or len({item["run"] for item in tests}) != 2:
        raise ValueError("Table 2 must test two different final policies.")
    by_name = {run["name"]: run for run in runs}
    if any(item["run"] not in by_name for item in tests):
        raise ValueError("A test refers to an unknown training run.")
    tested_methods = {by_name[item["run"]]["method"] for item in tests}
    if tested_methods != {"exploring_starts", "epsilon_greedy"}:
        raise ValueError("Test exploring starts and one epsilon-greedy policy.")
    test_seeds = [item["seed"] for item in tests]
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in test_seeds):
        raise ValueError("Test seeds must be nonnegative integers.")
    if len(set(test_seeds)) != 2 or set(test_seeds).intersection(training_seeds):
        raise ValueError("Test seeds must be distinct and separate from training seeds.")


def generate_episode(sim: SampleMarket, greedy: list[int], start: int, epsilon: float,
                     stream: ReturnStream, rng: np.random.Generator,
                     forced_first_action: int | None = None):
    """Keep the policy frozen for the whole episode and simulate all the way to exit."""
    pairs, rewards, first_times = [], [], {}
    state = start
    while state < sim.m:
        if not pairs and forced_first_action is not None:
            action = forced_first_action
        elif epsilon > 0 and rng.random() < epsilon:
            available = sim.actions[state]
            action = available[int(rng.integers(len(available)))]
        else:
            action = greedy[state]
        pair = state * sim.n_actions + action
        first_times.setdefault(pair, len(pairs))
        outcome = stream.take()
        pairs.append(pair)
        rewards.append(sim.rewards[pair][outcome])
        state = sim.next_state[pair][outcome]
        if state < 0:
            raise RuntimeError("Simulation attempted an infeasible trade.")
    return pairs, rewards, first_times, state


def update_first_visit(q: list[float], counts: list[int], pairs: list[int],
                       rewards: list[float], first_times: dict[int, int], gamma: float) -> None:
    """Backward returns, but update only the earliest occurrence of each pair.

    A backward 'seen' set would incorrectly implement last-visit updates.
    The forward-generated first_times explicitly avoids that error.
    """
    total = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        total = rewards[t] + gamma * total
        pair = pairs[t]
        if first_times[pair] == t:
            counts[pair] += 1
            q[pair] += (total - q[pair]) / counts[pair]


def improve_visited(sim: SampleMarket, q: list[float], greedy: list[int],
                    visited_pairs) -> None:
    """Improve only visited states, breaking exact ties by menu order."""
    visited_states = {pair // sim.n_actions for pair in visited_pairs}
    for state in visited_states:
        available = sim.actions[state]
        best = available[0]
        for action in available[1:]:
            if q[state * sim.n_actions + action] > q[state * sim.n_actions + best]:
                best = action
        greedy[state] = best


def frozen_policy(model: Model, greedy: np.ndarray, epsilon: float) -> np.ndarray:
    """The actual epsilon-greedy distribution, including its exploration mass."""
    weights = model.feasible.T.astype(float)
    weights *= epsilon / weights.sum(axis=1, keepdims=True)
    weights[np.arange(len(model.grid)), greedy] += 1 - epsilon
    if not np.allclose(weights.sum(axis=1), 1, atol=1e-14, rtol=0):
        raise ArithmeticError("Frozen policy probabilities do not sum to one.")
    return weights


def evaluate_frozen(model: Model, greedy: np.ndarray, epsilon: float,
                    tolerance: float) -> tuple[np.ndarray, float, np.ndarray]:
    weights = frozen_policy(model, greedy, epsilon)
    transition = np.einsum("sa,asj->sj", weights, model.transition)
    reward = np.einsum("sa,as->s", weights, model.reward)
    value = np.linalg.solve(np.eye(len(model.grid)) - model.gamma * transition, reward)
    residual = float(np.max(np.abs(reward + model.gamma * (transition @ value) - value)))
    if not np.isfinite(value).all() or residual > tolerance:
        raise ArithmeticError(f"Frozen-policy evaluation residual {residual:.3e} exceeds tolerance.")
    return value, residual, weights


def run_label(run: dict) -> str:
    if run["method"] == "exploring_starts":
        return "Greedy after exploring starts"
    return f"Epsilon-greedy (epsilon={run['epsilon']:g})"


def train_one(sim: SampleMarket, model: Model, settings: dict, run: dict,
              benchmark: dict, evaluation_tolerance: float) -> dict:
    """Train from its own Q=0; no known-law action values enter these updates."""
    q = [0.0] * (sim.m * sim.n_actions)
    counts = [0] * len(q)
    greedy = [model.names.index(settings["initial_portfolio"])] * sim.m
    stream, rng = random_streams(run["seed"], sim)
    epsilon = float(run["epsilon"]) if run["method"] == "epsilon_greedy" else 0.0
    checkpoints = set(settings["checkpoints"])
    snapshots = []
    total_steps = max_length = 0
    started = last_log = time.monotonic()
    for episode in range(1, settings["training_episodes"] + 1):
        forced = None
        start = model.x0_index
        if run["method"] == "exploring_starts":
            start, forced = sim.feasible_pairs[int(rng.integers(len(sim.feasible_pairs)))]
        pairs, rewards, first_times, terminal = generate_episode(
            sim, greedy, start, epsilon, stream, rng, forced)
        update_first_visit(q, counts, pairs, rewards, first_times, model.gamma)
        improve_visited(sim, q, greedy, first_times)
        total_steps += len(rewards)
        max_length = max(max_length, len(rewards))
        if episode in checkpoints:
            # This solve evaluates a frozen policy and never changes Q or RNG.
            policy = np.asarray(greedy, dtype=int)
            value, residual, weights = evaluate_frozen(model, policy, epsilon, evaluation_tolerance)
            raw_gap = float(benchmark["value"][model.x0_index] - value[model.x0_index])
            numeric_slack = (benchmark["error_bound"] + residual / (1 - model.gamma)
                             + 64 * np.finfo(float).eps / (1 - model.gamma))
            if raw_gap < -numeric_slack:
                raise ArithmeticError("Learned policy exceeds the Task 2 benchmark beyond numerical precision.")
            snap = {
                "episodes": episode, "greedy": policy.copy(),
                "q": np.asarray(q).reshape(sim.m, sim.n_actions).copy(),
                "counts": np.asarray(counts).reshape(sim.m, sim.n_actions).copy(),
                "value_x0": float(value[model.x0_index]),
                "optimality_gap": max(0.0, raw_gap), "raw_optimality_gap": raw_gap,
                "evaluation_residual": residual,
                "greedy_portfolio_x0": model.names[greedy[model.x0_index]],
                "mean_training_episode_weeks": total_steps / episode,
            }
            snapshots.append(snap)
            print(f"{run['name']}: episodes={episode}, value={snap['value_x0']:.8f}, "
                  f"gap={snap['optimality_gap']:.6f}, "
                  f"greedy(x0)={snap['greedy_portfolio_x0']}", flush=True)
            last_log = time.monotonic()
        elif episode % 1000 == 0 and time.monotonic() - last_log >= 20:
            print(f"{run['name']}: {episode}/{settings['training_episodes']} complete episodes", flush=True)
            last_log = time.monotonic()
    return {"run": run, "epsilon": epsilon, "snapshots": snapshots,
            "training_total_weeks": total_steps, "max_training_episode_weeks": max_length,
            "elapsed_seconds": time.monotonic() - started}


def test_final(sim: SampleMarket, model: Model, trained: dict, seed: int,
               episodes: int, evaluation_tolerance: float) -> tuple[dict, list[list]]:
    """Fresh episodes from x0; never update the trained policy during testing."""
    greedy = trained["snapshots"][-1]["greedy"].tolist()
    stream, rng = random_streams(seed, sim)
    low = high = total_weeks = 0
    rows = []
    for episode in range(1, episodes + 1):
        _, rewards, _, terminal = generate_episode(
            sim, greedy, model.x0_index, trained["epsilon"], stream, rng)
        is_low = terminal == sim.m
        low += int(is_low)
        high += int(not is_low)
        total_weeks += len(rewards)
        rows.append([trained["run"]["name"], seed, episode,
                     "Low" if is_low else "High", len(rewards)])
    if low + high != episodes:
        raise ArithmeticError("Exit counts do not match the number of complete test episodes.")
    _, _, weights = evaluate_frozen(model, np.asarray(greedy), trained["epsilon"], evaluation_tolerance)
    transition = np.einsum("sa,asj->sj", weights, model.transition)
    rhs = np.column_stack((np.ones(sim.m),
                           np.einsum("sa,as->s", weights, model.low),
                           np.einsum("sa,as->s", weights, model.high)))
    exact = np.linalg.solve(np.eye(sim.m) - transition, rhs)[model.x0_index]
    record = {
        "run": trained["run"]["name"], "policy": run_label(trained["run"]),
        "epsilon": trained["epsilon"], "seed": seed, "episodes": episodes,
        "lower_exit_count": low, "upper_exit_count": high,
        "lower_exit_fraction": low / episodes, "upper_exit_fraction": high / episodes,
        "mean_exit_weeks": total_weeks / episodes,
        "known_law_exit_diagnostic": {
            "mean_exit_weeks": float(exact[0]),
            "lower_exit_probability": float(exact[1]),
            "upper_exit_probability": float(exact[2]),
        },
    }
    print(f"TEST {record['run']}: N={episodes}, Low={low/episodes:.4f}, "
          f"High={high/episodes:.4f}, mean weeks={total_weeks/episodes:.2f}", flush=True)
    return record, rows


def write_csv(path: Path, columns: list[str], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def save_results(output: Path, model: Model, market_config: dict, settings: dict,
                 policy_settings: dict, benchmark: dict, trained: list[dict],
                 tests: list[dict], test_rows: list[list]) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    checkpoint_rows, policy_rows, q_rows = [], [], []
    arrays = {"wealth": model.grid, "benchmark_value": benchmark["value"],
              "benchmark_policy": benchmark["policy"]}
    runs_summary = []
    for item in trained:
        run = item["run"]
        snapshots = item["snapshots"]
        for snap in snapshots:
            checkpoint_rows.append([run["name"], run["method"], item["epsilon"], run["seed"],
                                    snap["episodes"], snap["value_x0"], snap["optimality_gap"],
                                    snap["greedy_portfolio_x0"], snap["evaluation_residual"],
                                    snap["mean_training_episode_weeks"]])
            for s, wealth in enumerate(model.grid):
                policy_rows.append([run["name"], snap["episodes"], float(wealth),
                                    model.names[int(snap["greedy"][s])]])
                for a in np.flatnonzero(model.feasible[:, s]):
                    q_rows.append([run["name"], snap["episodes"], float(wealth), model.names[int(a)],
                                   float(snap["q"][s, a]), int(snap["counts"][s, a])])
        final = snapshots[-1]
        arrays[f"{run['name']}_q"] = final["q"]
        arrays[f"{run['name']}_counts"] = final["counts"]
        arrays[f"{run['name']}_greedy"] = final["greedy"]
        runs_summary.append({
            "run": run, "label": run_label(run), "epsilon": item["epsilon"],
            "first_checkpoint_greedy_x0": snapshots[0]["greedy_portfolio_x0"],
            "last_checkpoint_greedy_x0": final["greedy_portfolio_x0"],
            "final_value_x0": final["value_x0"], "final_optimality_gap": final["optimality_gap"],
            "training_total_weeks": item["training_total_weeks"],
            "max_training_episode_weeks": item["max_training_episode_weeks"],
            "elapsed_seconds": item["elapsed_seconds"],
            "feasible_pairs": int(model.feasible.sum()),
            "visited_pairs": int(np.count_nonzero(final["counts"][model.feasible.T])),
            "minimum_first_visit_count": int(final["counts"][model.feasible.T].min()),
            "maximum_first_visit_count": int(final["counts"][model.feasible.T].max()),
        })
    write_csv(output / "task3_checkpoints.csv",
              ["run", "method", "epsilon", "seed", "episodes", "value_x0", "optimality_gap",
               "greedy_portfolio_x0", "evaluation_residual", "mean_training_episode_weeks"], checkpoint_rows)
    write_csv(output / "task3_checkpoint_policies.csv", ["run", "episodes", "wealth", "greedy_portfolio"], policy_rows)
    write_csv(output / "task3_action_values.csv", ["run", "episodes", "wealth", "portfolio", "q", "first_visit_count"], q_rows)
    write_csv(output / "table2.csv",
              ["policy", "episodes", "lower_exit_fraction", "upper_exit_fraction", "mean_exit_weeks"],
              ([t["policy"], t["episodes"], t["lower_exit_fraction"], t["upper_exit_fraction"], t["mean_exit_weeks"]]
               for t in tests))
    write_csv(output / "task3_test_episodes.csv", ["run", "seed", "episode", "exit", "weeks"], test_rows)
    np.savez_compressed(output / "task3_final_policies.npz", **arrays)
    latex = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Policy & Fraction $Y_\tau<L$ & Fraction $Y_\tau\ge H$ & Mean $\tau$ (weeks)\\",
             r"\midrule"]
    for test in tests:
        label = (r"Greedy after exploring starts" if test["epsilon"] == 0
                 else rf"$\varepsilon$-greedy ($\varepsilon={test['epsilon']:g}$)")
        latex.append(f"{label} & {test['lower_exit_fraction']:.4f} & "
                     f"{test['upper_exit_fraction']:.4f} & {test['mean_exit_weeks']:.2f}" + r"\\")
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "table2.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    first_last = "; ".join(
        f"{item['run']['name']}: {item['snapshots'][0]['greedy_portfolio_x0']} -> "
        f"{item['snapshots'][-1]['greedy_portfolio_x0']}" for item in trained)
    caption = (
        "Optimality gap from x0=100 at the declared training checkpoints. "
        "Values are computed under the known law for frozen policies: deterministic greedy after "
        "exploring starts, and actual epsilon-greedy policies with exploration retained. "
        "Greedy portfolio at x0 at first and last checkpoints: " + first_last + "."
    )
    (output / "figure3_caption.txt").write_text(caption + "\n", encoding="utf-8")
    tex_first_last = "; ".join(
        f"{latex_escape(item['run']['name'])}: "
        f"{latex_escape(item['snapshots'][0]['greedy_portfolio_x0'])}"
        r"$\to$"
        f"{latex_escape(item['snapshots'][-1]['greedy_portfolio_x0'])}" for item in trained)
    (output / "figure3_caption.tex").write_text(
        r"\textbf{Figure 3.} Optimality gap $v^*(100)-v_{\pi_n}(100)$ versus training episodes $n$. "
        r"Frozen policies are evaluated under the known law, retaining $\varepsilon$ exploration. "
        "First/last checkpoint greedy portfolios at 100: " + tex_first_last + ".\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    for item in trained:
        ax.plot([s["episodes"] for s in item["snapshots"]],
                [s["optimality_gap"] for s in item["snapshots"]],
                marker="o", linewidth=1.6, label=run_label(item["run"]))
    ax.set_xscale("log")
    ax.set(xlabel="Training episodes n (log scale)",
           ylabel=r"$v^*(x_0)-v_{\pi_n}(x_0)$", title="Task 3: First-visit Monte Carlo control")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    lines = [f"{item['run']['name']}: {item['snapshots'][0]['greedy_portfolio_x0']}"
             f" -> {item['snapshots'][-1]['greedy_portfolio_x0']}" for item in trained]
    fig.text(0.5, 0.01, "Greedy portfolio at x0, first -> last checkpoint\n" + "; ".join(lines),
             ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(output / "exploration_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(output / "exploration_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    summary = {
        "market_config": market_config, "settings": settings, "task2_settings": policy_settings,
        "benchmark_value_x0": float(benchmark["value"][model.x0_index]),
        "benchmark_bellman_residual": benchmark["residual"],
        "training_update": "Discounted return from the first visit of each state-action pair; incremental sample mean.",
        "training_sampler": "Independent Bernoulli draw per stock/week, then deterministic trade lookup; no known-law Q updates.",
        "rng": "PCG64 via numpy.default_rng; each root seed spawns stock and action streams using SeedSequence.",
        "es_start_distribution": f"Uniform over all {int(model.feasible.sum())} feasible state-action pairs.",
        "epsilon_greedy_start": "x0, including an epsilon-greedy first action.",
        "termination": "Every training and test episode runs to actual exit; no truncation.",
        "checkpoint_evaluation": "Known-law evaluation of frozen policies; epsilon exploration retained.",
        "table2_source": "Equal numbers of fresh sampled episodes; theoretical exit diagnostics are separate.",
        "runs": runs_summary, "tests": tests, "figure3_caption": caption,
        "versions": {"python": platform.python_version(), "python_executable": sys.executable,
                     "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    (output / "task3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=root / "task1_config.json")
    parser.add_argument("--settings", type=Path, default=root / "task3_config.json")
    parser.add_argument("--policy-settings", type=Path, default=root / "task2_config.json")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs/task3")
    args = parser.parse_args()
    try:
        market_config = json.loads(args.config.read_text(encoding="utf-8"))
        settings = json.loads(args.settings.read_text(encoding="utf-8"))
        policy_settings = json.loads(args.policy_settings.read_text(encoding="utf-8"))
        model = build_model(market_config)
        validate_settings(model, settings)
        benchmark = policy_iteration(model, policy_settings)
        print(f"Task 2 benchmark v(x0): {benchmark['value'][model.x0_index]:.10f}", flush=True)
        sim = SampleMarket.build(model, market_config)
        print(f"Exploring-start support: {len(sim.feasible_pairs)} feasible pairs", flush=True)
        evaluation_tolerance = policy_settings["evaluation_tolerance"]
        trained = [train_one(sim, model, settings, run, benchmark, evaluation_tolerance)
                   for run in settings["runs"]]
        by_name = {item["run"]["name"]: item for item in trained}
        tests, test_rows = [], []
        for spec in settings["test"]["policies"]:
            test, rows = test_final(sim, model, by_name[spec["run"]], spec["seed"],
                                    settings["test"]["episodes"], evaluation_tolerance)
            tests.append(test)
            test_rows.extend(rows)
        summary = save_results(args.output_dir, model, market_config, settings, policy_settings,
                               benchmark, trained, tests, test_rows)
    except (ValueError, KeyError, OSError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Results: {args.output_dir.resolve()}")
    print("Final gaps:")
    for run in summary["runs"]:
        print(f"  {run['run']['name']}: {run['final_optimality_gap']:.8f}")


if __name__ == "__main__":
    main()

