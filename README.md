# Budget-Constrained SEIR Recalibration

This course project studies when a forecasting surrogate should be recalibrated when only six oracle updates are available. The true process is a stochastic SEIR simulator; the surrogate is deterministic and receives the current true transmission rate only when a policy selects `RECALIBRATE`.

## Experiments

The single experiment entry point compares DQN, error thresholds `0.003` and `0.005`, and a fixed schedule.

- **Fixed trajectory:** the existing 160-day slow-rise, sudden-drop, sudden-rise, slow-decrease beta trajectory. The fixed baseline recalibrates on days `40, 60, 80, 100, 120, 140`.
- **Random trajectory:** four beta changes are generated independently for every episode. Episodes end at epidemic extinction or the 240-day safety cap. The fixed baseline recalibrates on days `30, 60, 90, 120, 150, 180`.

Random event gaps are uniform integers from 2 through 30 days. Event duration first selects a short or long group with probability 0.5 each. Short durations use a truncated normal with mean 3 and standard deviation 1.22 on `[1, 10]`; long durations use mean 25 and standard deviation 7.4 on `[11, 40]`. Samples are rounded to integer days. New beta values are uniform on `[0.15, 0.85]` and differ from the previous target by at least 0.10.

Schedules whose fourth event exceeds day 239 are rejected as a whole. Duration 1 produces a jump; longer durations linearly interpolate between the old and new beta, including both endpoints. Random episodes terminate after `E + I <= 1` for seven consecutive days (checking from day 14), or at day 240. Scheduled changes after extinction are not forced to occur.

## Training and testing

DQN uses three training seeds (`123, 456, 789`), 500 training episodes per seed, and no validation split. Testing uses 100 paired episodes. Every policy sees the same epidemic seeds and, for the random tier, the same held-out trajectory seeds.

An action enters replay only after its complete seven-day forecast path is observed. The training error is:

```text
0.3 * one-step normalized SEIR MAE + 0.7 * complete seven-day path normalized SEIR MAE
```

All compartment errors are normalized by population and averaged over S/E/I/R. Forecasts start from the current true state each day and hold the surrogate beta constant over the next seven days. Recalibration reads current beta before truth advances. It neither exposes future beta nor changes the epidemic.

The DQN observation has 22 features: four normalized compartments, 14 causal error signals, their mean and trend, remaining budget fraction, and normalized days since recalibration. Before paths mature, its error signal uses one-step error; afterward it uses newly matured mixed error. Threshold policies instead compare the 14-day rolling mean of one-step errors with their threshold, subject to a seven-day cooldown. The final six incomplete paths are excluded; the final complete replay transition is terminal.

Test epidemic seeds are `10000..10099`; random test trajectory seeds are `1000000..1000099`. Training trajectory seeds use `10_000_000_000 + training_seed * 1_000_000 + episode`. The random tier measures unseen draws from the same distribution, not out-of-distribution or fixed-trained-to-random transfer.

## Running

```bash
python3 -m pip install -r requirements.txt
python3 -m experiments.run_course_experiments
```

Run one tier or a small smoke experiment:

```bash
python3 -m experiments.run_course_experiments --tiers fixed
python3 -m experiments.run_course_experiments --tiers random
python3 -m experiments.run_course_experiments --training-episodes 2 --evaluation-episodes 2 --training-seeds 123 --output-dir results/smoke
```

Run regression tests:

```bash
python3 -m unittest discover -s tests -v
```

Use `--config configs/course_project.yaml` to select the configuration and `--output-dir` to select a new output directory. Python 3.10+ is recommended. The default full command trains three models per tier for 500 episodes and evaluates each on 100 test episodes; it is not a smoke run. Rerunning into the same output directory overwrites corresponding artifacts. The current entry point trains before evaluating; it does not offer a checkpoint-only evaluation flag.

## Outputs

Each tier writes to `results/course_project/<tier>/`:

- model checkpoints and per-seed training logs
- training and test trajectory manifests
- step-level test trajectories
- aligned seven-day `S/E/I/R` forecast paths
- episode, aggregate, and paired-difference summaries
- prediction, beta tracking, SEIR trajectory, budget, and recalibration-timing figures

For variable-length random episodes, average daily one-step error, mean complete-path error, and mean mixed error are the primary metrics. Cumulative error is retained together with episode length.

## Completed results

The local full-run artifacts used in `report/final_report.tex` contain 500 training episodes for each seed in each tier and 100 paired tests per policy/checkpoint. Generated results and checkpoints are ignored by Git; regenerate them using the commands above. Error values below are normalized, with mixed errors multiplied by 1,000 for readability.

| Tier | Policy | Mean mixed error × 1,000 | Mean updates |
| --- | --- | ---: | ---: |
| Fixed | Fixed schedule | 5.230 | 6.00 |
| Fixed | Threshold 0.003 | 3.423 | 3.59 |
| Fixed | Threshold 0.005 | 4.562 | 2.33 |
| Fixed | DQN | 1.554 | 5.86 |
| Random | Fixed schedule | 1.984 | 5.39 |
| Random | Threshold 0.003 | 1.956 | 1.54 |
| Random | Threshold 0.005 | 2.489 | 1.02 |
| Random | DQN | 1.232 | 5.35 |

Aggregate summaries first average DQN checkpoints within each test episode, then compute mean/std across the 100 episodes. These standard deviations are not training-seed uncertainty or confidence intervals. DQN and thresholds use different realized budgets; this is not a matched-budget ablation.

## Development and attribution

All project-specific code was independently designed and developed by me, with AI assistance for implementation, debugging, and code refinement. I was responsible for the overall methodology, system design, experimental setup, and validation of the results.

## Code organization and API guide

The following inventory covers the repository's Python modules and their classes/functions. Constructors initialize parameters, and package `__init__.py` files identify importable packages without running experiments.

### Environment and forecasting

| File | Classes and functions |
| --- | --- |
| `envs/true_simulator.py` | `SEIRState` stores S/E/I/R/time; `as_dict()` serializes it. `StochasticSEIRSimulator` owns stochastic truth and its RNG. `_validate_parameters()` checks inputs; `_initial_state()` creates initial counts; `reset()` restores counts/reseeds; `get_true_beta()` reads the current scheduled rate (holding the last value beyond its array); `get_beta_schedule()` returns a copy; `get_state()` and `clone_state()` expose snapshots; `_checked_state()` checks nonnegativity/population conservation; `step()` samples one day of transitions. |
| `envs/surrogate_model.py` | `DeterministicSEIRSurrogate` holds forecasting parameters. `_validate_parameters()` checks them; `reset()` restores initial beta; `recalibrate(true_beta)` applies an oracle update; `step_forecast()` computes expected one-day transitions; `forecast()` rolls out a path from a supplied state. |
| `envs/recalibration_env.py` | `StepResult` stores observation/reward/done/info; `__iter__()` supports tuple unpacking. `RecalibrationEnv` couples truth and surrogate with WAIT/RECALIBRATE actions. `_validate()` checks configuration; `observation_size` computes input dimension; `reset()` clears histories/budget; `step()` applies the action, forecasts, advances truth, scores errors, and returns diagnostics. `_push()` maintains fixed-length histories; `_compute_error()` computes configured immediate error; `_path_mae()` computes normalized compartment MAE; `_mature()` scores a complete observed path; `_stats()` computes last/mean/trend errors; `_observation()` packs policy features; `_check_done()` implements fixed-horizon/extinction/cap termination. |

### DQN and baselines

| File | Classes and functions |
| --- | --- |
| `agents/networks.py` | `QNetwork` is a two-hidden-layer ReLU MLP; `forward()` computes WAIT/RECALIBRATE Q-values. |
| `agents/replay_buffer.py` | `ReplayBuffer` stores circular transition arrays. `add()` inserts/replaces a transition; `sample()` selects a seeded minibatch without replacement; `__len__()` reports occupied capacity. |
| `agents/dqn_agent.py` | `DQNAgent` manages online/target networks, optimizer, exploration and replay. `_epsilon()`/`current_epsilon()` compute/expose linear exploration decay; `select_action()` chooses an action and advances training action count; `act()` performs epsilon-greedy selection; `store_transition()` adds replay data; `update()` gates optimization on replay size and synchronizes targets; `train_step()` computes Huber TD loss, clips gradients and updates weights; `update_target()` copies weights; `save()`/`load()` serialize/restore network weights and validate dimensions. Checkpoints are for inference, not full optimizer/replay training resumption. |
| `baselines/fixed_schedule.py` | `FixedDaysPolicy` is the active baseline: `reset()` is stateless; `action()` triggers on explicit days if budget remains. `FixedSchedulePolicy` is a retained interval-based helper: `reset()` restarts its clock; `action()` checks interval/start/cooldown/budget. Both expose legacy `act()` wrappers; course experiments use `action()`, not those wrappers. |
| `baselines/threshold.py` | `ThresholdPolicy` checks rolling one-step error, remaining budget and cooldown. `reset()` is stateless; `action()` implements the threshold and optional trend rule; `act()` is a legacy wrapper. The course runner uses direct thresholds with trend disabled. |

### Experiment pipeline

| File | Classes and functions |
| --- | --- |
| `experiments/trajectories.py` | `BetaEvent` records an event's time/duration/endpoint rates/group; `as_dict()` serializes it. `BetaTrajectory` bundles tier/seed/schedule/events. `fixed_trajectory()` reproduces the 160-day reference. `_truncated_rounded_normal()` samples duration values; `_sample_duration()` chooses a duration group; `_sample_target_beta()` enforces rate separation; `random_trajectory()` generates four events within the cap; `manifest_rows()` serializes event provenance. |
| `experiments/common.py` | `make_env()` constructs isolated truth/surrogate/environment objects for a trajectory; `make_agent()` centralizes DQN creation; `save_csv()` creates parent directories and writes tables. |
| `experiments/run_course_experiments.py` | `DQNPolicy.reset()` is stateless and `action()` chooses a greedy test action. `trajectory_for()` dispatches fixed/random generation; `training_trajectory_seed()` allocates training seeds; `fixed_policy()` chooses tier-specific explicit dates; `_store_ready()` inserts a scored replay item and requests an update; `train_episode()` buffers delayed rewards and handles the terminal tail; `train_agent()` trains/saves one checkpoint and manifests; `evaluate_policy()` runs paired tests and records complete aligned forecast paths; `summarize_episodes()` reduces daily records; `aggregate_summary()` balances checkpoint counts; `paired_differences()` joins DQN and baselines on test identity; `run_tier()` coordinates training/testing/output/plots; `run()` loads config and dispatches tiers; `main()` parses CLI arguments. |

### Diagnostics, utilities, tests, and report

| File | Classes and functions / purpose |
| --- | --- |
| `diagnostics/plots.py` | `_save()` writes/closes figures; `_change_spans()` infers beta-change spans; `plot_prediction_performance()` plots balanced error distributions; `plot_budget_and_timing()` plots update counts and episode-normalized timing; `plot_beta_tracking()` plots representative truth/estimated beta with updates; `plot_representative_seir()` plots aligned SEIR forecasts at seven-day origin spacing; `make_all_plots()` runs the figure suite. |
| `utils/config.py` | `load_config()` reads YAML; `ensure_output_dirs()` creates the configured result directory (a retained convenience helper). |
| `utils/seed.py` | `set_seed()` seeds Python, NumPy and PyTorch RNGs. |
| `configs/course_project.yaml` | Documents simulator, surrogate, environment, DQN and testing defaults. In the current runner, tier durations/schedules and trajectory distribution parameters are implemented in code; the `tiers` block documents these settings rather than providing complete runtime overrides. `--output-dir` controls the actual output destination. |
| `tests/test_course_project.py` | `TrajectoryTests` checks reference values, random constraints/reproducibility and seed separation. `EnvironmentAndPolicyTests` checks baseline triggering, current-beta oracle updates, budget/termination/population conservation and delayed replay. `SmokeTest` runs both tiers at reduced size and checks output artifacts. `setUp()` loads the test config; `unittest.main()` supports direct execution. |
| `requirements.txt` | Python dependency requirements. |
| `.gitignore` | Excludes generated experiment outputs, checkpoints, caches and local editor files. |
| `report/final_report.tex` | NeurIPS 2024 report source, with embedded references and a TikZ method illustration. |
| `report/figures/` | Copies of the full-run diagnostic figures used by the report. |
