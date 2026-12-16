# RL Sandbox development roadmap

## Delivered
- **v0.1:** Beacon Run, Double DQN, replay, separate validation/evaluation, offline dashboard.
- **v0.2:** generic task adapters, Orbital Catch, exact checkpoint resume, paired uncertainty and compare-to-incumbent gate.
- **v0.3:** bounded campaign specifications, policy bundles, champion registry, visible-action filtering, curriculum, training-only path shaping, and retained rejected candidates.
- **v0.4:** visit-memory observation variant, rotational replay augmentation, fresh benchmark improvement over v0.1 on the same maps, experiment evidence and downloadable dashboards.

- **v0.5:** robust validation and mixed-difficulty curriculum; real paired promotion of v0.5 visit-memory model over v0.4 on a new joint benchmark; interaction budgets.

- **v0.6:** warm-start campaigns, configurable exploration and hard-map mix, two successive real same-family promotions, CLI benchmark loading and interaction budgets.

## Next
- Run controlled multi-seed ablations to distinguish observation, filtering, path feedback and augmentation effects.
- Time/step budgets in addition to episode budgets; campaign restart, job queue and compute tracking.
- Additional original games with different observation and action spaces; implement PPO/actor-critic and compare against DQN where appropriate.
- Interactive environment builder, task adapters for externally provided environments, and local worker management.

## Promotion rules
Retain earlier checkpoints. Choose on validation only. Require a fresh final benchmark version for each promotion decision, verify the candidate/previous champion hashes and report uncertainty on paired map outcomes. Never describe a rejected challenger or cross-task change as a promoted champion. Never use the opened test results to select which candidate receives that same test.

- **v0.7 chess track:** standard chess move generation, full-game self-play baseline, endgame-specific afterstate RL and reward-driven policy search, legal-game replay dashboard and bounded chess candidate campaigns. Next chess focus: stronger full-game self-play/search, calibrated engine comparisons, and broader endgame/tactical curricula.
