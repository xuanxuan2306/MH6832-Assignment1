# MH6832 Assignment 1: Portfolio optimization in a binomial market

This project compares value iteration, policy iteration, and first-visit Monte Carlo control on the same finite wealth model. It contains the code, configurations, and numerical results used in the report by Qiu Xuanhua.

## Requirements

The experiments were run with:

- Python 3.10.22
- NumPy 2.2.6
- Matplotlib 3.10.9

The two Python packages are pinned in `requirements.txt`. No market data, GPU, TensorFlow, or additional services are needed. Keep the three task scripts together: Task 2 imports the market model from Task 1, and Task 3 imports the model and the policy-iteration benchmark.

## Setup on another computer

Download the repository as a ZIP and extract it, or clone it with Git. Open a terminal in the repository root, where this README and the three task scripts are located.

On Linux or macOS with Python 3.10 available:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, using PowerShell and the Python launcher:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the Windows commands below, replace `python` with `.\.venv\Scripts\python.exe` if the virtual environment has not been activated. These setup commands are for a new environment; they are not needed in the existing `py310` environment used for the experiments.

## Reproduce the results

Run these commands from the repository root, in order:

```bash
python -B task1_value_iteration.py --config task1_config.json --diagnostics
python -B task2_policy_iteration.py --config task1_config.json --settings task2_config.json
python -B task3_mc_control.py --config task1_config.json --policy-settings task2_config.json --settings task3_config.json --output-dir outputs/task3
```

The first command reproduces Figure 1. The second reproduces Figure 2 and Table 1. The third runs all three Monte Carlo experiments and the fresh test episodes, reproducing Figure 3 and Table 2. Results are written under `outputs/task1`, `outputs/task2`, and `outputs/task3`. Re-running a command replaces that task's generated results.

Task 3 also works without arguments from another directory: its default configuration and output paths are relative to the script. Tasks 1 and 2 require the arguments shown above.

## Files

| File | Purpose |
| --- | --- |
| `task1_value_iteration.py` | Shared market model and synchronous value iteration |
| `task2_policy_iteration.py` | Direct policy evaluation, policy improvement, and comparison with Task 1 |
| `task3_mc_control.py` | First-visit Monte Carlo control, checkpoint evaluation, and fresh testing |
| `task1_config.json` | Market, wealth grid, portfolio menu, utility, discount, and VI tolerance |
| `task2_config.json` | Initial policy, numerical tolerances, and Table 1 wealth levels |
| `task3_config.json` | Exploration rates, seeds, checkpoints, and training/test budgets |
| `requirements.txt` | Python package versions |
| `MH6832_Report_Qiu_Xuanhua.tex` | Completed report source based on the supplied template |
| `MH6832_Report_Qiu_Xuanhua.pdf` | Compiled two-page report |
| `outputs/` | Figures, tables, value functions, and run summaries |

The original assignment PDF and blank report template are reference material, not runtime dependencies.

## Common market and wealth model

There are ten stocks. Each has weekly returns +0.10 and -0.10, with up probabilities 0.42, 0.44, ..., 0.60. Returns are independent across stocks and weeks.

The nonterminal wealth grid is 80, 81, ..., 119, with lower boundary 80, initial wealth 100, and upper boundary 120. Risk aversion is alpha=0.01 and the weekly discount factor is gamma=0.95.

| Portfolio | Investment per stock | Total investment | Mean weekly profit | Weekly profit variance |
| --- | ---: | ---: | ---: | ---: |
| A50 | 5 | 50 | 0.10 | 2.46600 |
| A80 | 8 | 80 | 0.16 | 6.31296 |
| A100 | 10 | 100 | 0.20 | 9.86400 |

Investments are fixed dollar amounts. A portfolio is available only when its total investment does not exceed current wealth. Remaining cash earns zero interest. Increasing investment raises both the mean and variance of profit in this menu.

For each trade, the code computes pre-projection wealth Y and reward `1-exp(-alpha*Y)`. Wealth below 80 exits at Low; wealth at least 120 exits at High. Otherwise, wealth is projected down to the grid and the fractional residual is discarded. The exiting trade earns its utility; terminal continuation values are zero. Rewards are scores, not additional cash.

High is reachable: four consecutive all-up weeks under the feasible A50 portfolio give 100 -> 105 -> 110 -> 115 -> 120, with positive probability. The known-law exit-time check in `outputs/task1/task1_diagnostics.json` gives mean lengths of about 143.13 and 42.07 weeks for the smallest- and largest-feasible-investment policies. These are fixed-policy diagnostics, not the sampled Table 2 results.

## Task 1: value iteration

The implementation enumerates all 1024 weekly return patterns under the known distribution. Starting from zero, each sweep updates every state using the previous sweep's value vector. It stops when the maximum absolute change is at most 1e-10. The final greedy action uses the first maximum in menu order.

Expected results:

```text
Sweeps: 390
v(x0): 12.3099359932
Greedy portfolio at x0: A50
Last sweep difference: 9.958e-11
Bellman residual: 9.388e-11
Sup-norm value error bound: 1.878e-09
```

Figure 1 is `outputs/task1/value_iteration.pdf`, with a PNG preview beside it. The CSV history includes sweep zero. `task1_values.csv` contains the final value and portfolio at every wealth level; `task1_summary.json` records the inputs and numerical checks. The optional `--diagnostics` flag also computes fixed-policy exit times and probabilities.

The stopping threshold controls successive updates. The reported value error bound is the final Bellman residual divided by `1-gamma`.

## Task 2: policy iteration

The initial policy chooses A50 at all states. Each policy is evaluated by solving `(I-gamma*P_pi)v=r_pi`. The maximum equation residual must be at most 1e-12. Improvement keeps the current action if it is within 1e-12 of the best score; otherwise, menu order resolves numerical ties. Iteration stops only when the entire policy is unchanged.

| Policy round | Value at 100 | States changed by the next improvement |
| --- | ---: | ---: |
| 0 | 12.2631666428 | 4 |
| 1 | 12.3099359947 | 0 |

There are two policy evaluations and one successful improvement. The maximum value difference from Task 1 is about 1.640e-9, below the comparison tolerance of 1e-8. All final portfolio choices agree. The final optimal Bellman residual is about 3.553e-15.

Figure 2 is `outputs/task2/policy_iteration.pdf`. Table 1 is available as `table1.csv` and `table1.tex` in the same directory:

| Wealth | Initial portfolio | After first improvement | Final portfolio |
| --- | --- | --- | --- |
| 80 | A50 | A80 | A80 |
| 100 | A50 | A50 | A50 |
| 119 | A50 | A100 | A100 |

`task2_policy_history.csv` records every evaluated policy and value vector. `task2_values.csv` contains the final values and the state-by-state Task 1 comparison. Task 3 uses the converged policy-iteration value as its optimal benchmark and recomputes it in memory under the same configuration.

## Task 3: first-visit Monte Carlo control

Three independent runs start with their own Q=0 and initial greedy action A50 at every state. Exact Q ties use the first action in menu order. Unvisited states retain their previous action.

| Run | Starting distribution | Fixed epsilon | Training root seed |
| --- | --- | ---: | ---: |
| ES | Uniform over all 100 feasible state-action pairs | 0 after the forced first action | 2026 |
| epsilon_005 | Initial wealth 100 | 0.05 | 2027 |
| epsilon_020 | Initial wealth 100 | 0.20 | 2028 |

Each run trains for 100,000 complete episodes. Checkpoints are 1,000, 5,000, 10,000, 50,000, and 100,000 episodes. Every episode runs to actual exit, without truncation. Each root seed spawns separate PCG64 stock-return and action streams through NumPy `SeedSequence`.

Training samples an independent up/down outcome for every stock each week. A deterministic lookup maps that sampled return pattern to the trade reward and next state; it contains no transition probabilities or expected rewards. Q is updated with the incremental sample mean of the discounted return from each pair's first visit in the episode. The forward-recorded first-visit positions prevent accidental last-visit updates when returns are calculated backwards. The policy is improved only after the whole episode has finished.

ES takes its sampled initial action and then follows the current deterministic policy. The on-policy runs use epsilon-greedy actions from the first trade, assigning each feasible action `epsilon/|A(x)|` and the greedy action an additional `1-epsilon`.

At each checkpoint, the frozen policy is evaluated under the known distribution, not by treating its Q estimates as exact values. Evaluation retains exploration for both epsilon-greedy runs. The known-law evaluation is used only for reporting and does not update Q. Its equation residual threshold is inherited from Task 2.

### Figure 3

Figure 3 is `outputs/task3/exploration_sensitivity.pdf`; its horizontal axis is logarithmic. All five checkpoints are plotted without smoothing.

| Episodes | ES gap | epsilon=0.05 gap | epsilon=0.20 gap |
| --- | ---: | ---: | ---: |
| 1,000 | 0.279159 | 0.484025 | 0.411162 |
| 5,000 | 0.195119 | 0.117477 | 0.281187 |
| 10,000 | 0.182797 | 0.138400 | 0.270485 |
| 50,000 | 0.019786 | 0.131421 | 0.225505 |
| 100,000 | 0.019786 | 0.113888 | 0.221217 |

The benchmark is `v*(100)=12.3099359947`. Final values are 12.29015014, 12.19604796, and 12.08871913 for ES, epsilon=0.05, and epsilon=0.20. First/last checkpoint greedy portfolios at 100 are A50/A50, A80/A50, and A50/A50, respectively.

All final gaps are below their first-checkpoint gaps. They need not decrease monotonically: the epsilon=0.05 gap rises between 5,000 and 10,000 episodes as sample estimates change. ES has the same frozen policy at the final two checkpoints, but has not reached the benchmark exactly. Larger epsilon improves action coverage while retaining more non-greedy choices during evaluation. These are single-seed results, not evidence of a universal ranking of exploration rates.

### Table 2

Testing uses 10,000 fresh episodes per final policy, all from wealth 100, with root seeds 3026 for ES and 3027 for epsilon=0.05. Policies are frozen throughout testing; the epsilon policy retains exploration.

| Policy | Lower exit fraction | Upper exit fraction | Mean exit weeks |
| --- | ---: | ---: | ---: |
| Greedy after ES | 0.1926 | 0.8074 | 182.6972 |
| epsilon-greedy, epsilon=0.05 | 0.2858 | 0.7142 | 175.5544 |

Both policies have greedy action A50 at 100. The epsilon=0.05 policy also selects A80 and A100 there with probability 0.05/3 each. Those portfolios have larger profit variances. In this test it has more lower exits and a shorter mean duration; the learned greedy policies also differ elsewhere, so the comparison does not isolate epsilon alone. Duration and exit probabilities should be interpreted alongside discounted utility.

All Table 2 numbers come from sampled test episodes. The summary separately records theoretical exit diagnostics, which are not substitutes for the sampled table. ES training uses random starting wealth, so its average training episode length is not directly comparable with the fixed-start test mean.

### Detailed Task 3 outputs

All files below are in `outputs/task3`:

| File | Contents |
| --- | --- |
| `task3_checkpoints.csv` | Checkpoint values, gaps, seeds, greedy actions, and evaluation residuals |
| `task3_checkpoint_policies.csv` | Greedy action at every state and checkpoint |
| `task3_action_values.csv` | Feasible-pair Q estimates and first-visit update counts |
| `task3_final_policies.npz` | Final Q, counts, greedy actions, and the benchmark |
| `task3_test_episodes.csv` | Exit and duration for all 20,000 fresh episodes |
| `table2.csv`, `table2.tex` | Sampled exit results in CSV and LaTeX |
| `figure3_caption.txt`, `figure3_caption.tex` | Caption including the first/last greedy choices |
| `task3_summary.json` | Complete configuration, numerical results, seeds, and interpreter/package versions |

Small differences in the final floating-point digits may occur across platforms. Recorded elapsed times depend on hardware and are not part of the numerical comparison.

## Report source

`MH6832_Report_Qiu_Xuanhua.tex` follows the supplied A4, 10-point template, with the author's name and matriculation number filled in. The included PDF has two pages. Figures and tables are included from `outputs`, so preserve that directory structure. The report crops the redundant caption area at the bottom of each generated plot; the axes and plotted data are unchanged, and the captions are typeset in the report.

The PDF was compiled with Tectonic 0.17.0. With an existing Tectonic installation, run from the repository root:

```bash
tectonic MH6832_Report_Qiu_Xuanhua.tex
```

With an existing XeLaTeX installation, use:

```bash
xelatex -interaction=nonstopmode -halt-on-error MH6832_Report_Qiu_Xuanhua.tex
xelatex -interaction=nonstopmode -halt-on-error MH6832_Report_Qiu_Xuanhua.tex
```

An alternative is to upload the report source and `outputs` directory to Overleaf, set this source as the main document, and select XeLaTeX. LaTeX is needed only to rebuild the report, not to run the numerical experiments. Check that any rebuilt PDF is at most two pages before submission.

## Reference

Sutton, R. S. and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, second edition. MIT Press. Chapters 4 and 5.
