# Development roadmap

## Version 0.1 — working baseline
- Seeded procedural game with measurable terminal outcomes.
- Trainable neural policy, checkpointing, independent evaluation.
- Random and hand-written strategy baselines, actual replay dashboard.
- Automated selection across runs, fixed training budget and stopping criterion.

## Version 0.2 — reusable environments
- Define a task adapter with observation/action specification, seedable reset, transition, termination, and task-specific score.
- Add another original game (e.g. resource collection or turn-based tactical arena).
- Store versioned environment definitions and immutable benchmark manifests.
- Support full optimizer/RNG/replay checkpoint restoration.
- Add regression gates and multi-seed uncertainty, not just best-seed results.

## Version 0.3 — experiment automation
- Experiment specification files, hyperparameter sweeps, compute budgets, and pause/resume.
- Automatically compare against a frozen baseline and retain the previous champion on regression.
- Keep validation, final tests, and harder out-of-distribution tasks separate.
- Record model architecture, reward configuration, seed, environment version, and code version in each run.

## Version 1.0 — expandable RL lab
- Interactive task builder, agent selection, run queue, and training monitoring.
- Additional algorithms (PPO for broader control, DQN variants for discrete actions).
- Local first; optionally schedule GPU workers once a backend and budget are defined.
- Reproducible exported policies and benchmark reports.

Acceptance criteria for later versions must be specific to each task; e.g. a selected trained agent beats both random and heuristic play on locked held-out maps and remains robust across independently trained seeds. Never promote a model just because training reward increases.
