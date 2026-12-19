# Local MCP integration

This optional read-only stdio server uses actual repository data. It does not train, select on frozen tests, promote checkpoints, edit files or execute shell commands. The benchmark was already opened; these are historical replay counts, not fresh evidence or Elo.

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

The smoke client starts the real server and exercises tool discovery, calls and invalid input. It accesses the existing replay and model index. Tested with Python 3.12 and MCP SDK 1.29.0; this uses the SDK v1 FastMCP API, unlike the separately distributed v2 lab. Nothing is uploaded and the server never starts training. An AI host can receive the returned metrics.
