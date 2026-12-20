# Local MCP integration

This optional stdio server uses actual repository data and can launch bounded chess self-play experiments. The two replay/registry tools are read-only. No tool runs arbitrary shell commands or overwrites published models. The benchmark was already opened; these are historical replay counts, not fresh evidence or Elo.

From the repository root, in Windows PowerShell (Python 3.11+):

```powershell
py -3 -m venv .venv-mcp
.\.venv-mcp\Scripts\python.exe -m pip install -r requirements-mcp.txt
.\.venv-mcp\Scripts\python.exe mcp_smoke.py
codex mcp add rl-sandbox -- "$PWD\.venv-mcp\Scripts\python.exe" "$PWD\rl_mcp.py"
codex mcp list
```

On Linux/macOS use `python3 -m venv .venv-mcp` and `.venv-mcp/bin/python`. Use absolute paths in the Codex registration. Restart the local Codex session. It launches the stdio server itself. No Tavily or API key is required by the server.

Tools:
- `compare_tactics(stratum)`: compares initial, parent and candidate on the pinned 256-position short-mate replay, including paired losses and regains. A forcing move does not necessarily use the shortest mate.
- `list_models()`: reads the existing model index (not an exhaustive directory listing, and not new validation).

Ask Codex: "Use RL Sandbox compare_tactics to identify where the candidate lost forcing moves. Then list the registered models." Results for all positions: 27 losses, 10 regains, net -17. The same benchmark must not be reused as independent improvement evidence.

The smoke client starts the real server and exercises tool discovery, calls and invalid input. It accesses the existing replay and model index. Tested with Python 3.12 and MCP SDK 1.29.0; this uses the SDK v1 FastMCP API, unlike the separately distributed v2 lab. Nothing is uploaded by the server; an AI host can receive the returned metrics.

## Bounded self-play jobs

Install the normal project dependencies as well (NumPy is required by the trainer):
```powershell
.\.venv-mcp\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-mcp\Scripts\python.exe mcp_train_demo.py
.\.venv-mcp\Scripts\python.exe mcp_job_smoke.py
```
The demo is a real MCP client; it discovers tools, requests training, polls, and retrieves evaluation. Use `--larger` for 24 games, 32 simulations and 100 updates. Both runs warm-start the published experimental selfplay-next checkpoint. The trainer produces a pre-frozen arena with a newly randomized evaluation seed. Starts are checked for training/arena overlap within each run; this does not guarantee independence from all historical or intermediate positions. Do not tune on these arenas and later claim independent strength evidence.

- `start_training(games, simulations, updates, pairs, limit, seed)`: one generation, max 24 games, 32 simulations, 100 updates, 6 opening pairs per kind, 64 plies and 240 seconds of trainer runtime. Only one job per server process; separate server processes can each run one. Paths are not user-controlled. No automatic promotion outside the run.
- `get_training_status(run_id)`: bounded log tail and status.
- `list_experiments()`: list saved local experiment statuses.
- `stop_training(run_id)`: kill the active trainer process owned by this MCP server, preserving partial files.
- `evaluate_model(run_id)`: verify the recorded arena/training traces and summarize the existing result, without running the arena again.

Results, frozen manifest, optimizer checkpoints and logs are kept under `runs/mcp-chess/<run_id>/`. A server restart cannot reattach to a former active job. Normal Python exit attempts to stop its child; abrupt termination is not a durable scheduler. Completed jobs can be inspected in a new session. Use the separate candidate checkpoint only explicitly; do not overwrite existing published weights. A tie, including capped games, offers no evidence of improvement. The original exploratory gate and no-Elo caveat still apply.
