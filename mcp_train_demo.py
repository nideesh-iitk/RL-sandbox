"""Run a real bounded training experiment entirely through MCP stdio calls."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def call(session, name, args):
    reply = await session.call_tool(name,args)
    if reply.isError:
        raise RuntimeError(f"{name}: {reply.content}")
    if reply.structuredContent is not None:
        return reply.structuredContent
    return json.loads(reply.content[0].text)

async def main(larger=False):
    root = Path(__file__).resolve().parent
    params = StdioServerParameters(command=sys.executable,args=[str(root/"rl_mcp.py")])
    async with stdio_client(params) as (read,write):
        async with ClientSession(read,write) as s:
            await s.initialize()
            tools = [t.name for t in (await s.list_tools()).tools]
            print("Discovered:",tools,flush=True)
            assert {"start_training","get_training_status","list_experiments","stop_training","evaluate_model"} <= set(tools)
            assert (await s.call_tool("start_training",{"games":999})).isError
            budget = ({"games":24,"simulations":32,"updates":100,"pairs":6,"limit":64,"seed":20261221} if larger else {"games":12,"simulations":16,"updates":40,"pairs":3,"limit":48,"seed":20261220})
            job = await call(s,"start_training",budget)
            run_id = job["run_id"]
            print("Started via MCP:",json.dumps(job),flush=True)
            assert (await s.call_tool("start_training",{})).isError
            while True:
                state = await call(s,"get_training_status",{"run_id":run_id})
                print("MCP status:",state["state"],flush=True)
                if state["state"] != "running":
                    break
                await asyncio.sleep(3)
            if state["state"] != "completed":
                raise RuntimeError(state)
            result = await call(s,"evaluate_model",{"run_id":run_id})
            print("MCP verified result:",json.dumps(result,indent=2),flush=True)
            listing=await call(s,"list_experiments",{})
            assert run_id in json.dumps(listing)
            assert result["counts"]["training_games"]==budget["games"]
            assert result["counts"]["arena_games"]==budget["pairs"]*4
            assert result["training_start_overlap"]==0
            (root/"runs/mcp-chess"/run_id/"mcp_result.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--larger", action="store_true")
    asyncio.run(main(parser.parse_args().larger))
