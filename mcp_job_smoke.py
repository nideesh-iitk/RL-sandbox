"""Protocol-level cancellation, input and training-registry regression."""
import asyncio
import json
from pathlib import Path
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp_train_demo import call

async def main():
    root=Path(__file__).resolve().parent
    params=StdioServerParameters(command=sys.executable,args=[str(root/"rl_mcp.py")])
    async with stdio_client(params) as (read,write):
        async with ClientSession(read,write) as s:
            await s.initialize()
            assert (await s.call_tool("get_training_status",{"run_id":"../../models"})).isError
            assert (await s.call_tool("start_training",{"simulations":33})).isError
            job=await call(s,"start_training",{"games":24,"simulations":32,"updates":100,"pairs":6,"limit":64})
            run_id=job["run_id"]
            assert (await s.call_tool("evaluate_model",{"run_id":run_id})).isError
            await call(s,"stop_training",{"run_id":run_id})
            for _ in range(100):
                state=await call(s,"get_training_status",{"run_id":run_id})
                if state["state"]!="running":break
                await asyncio.sleep(.05)
            assert state["state"]=="cancelled", state
            assert (await s.call_tool("evaluate_model",{"run_id":run_id})).isError
            print("PASS: path rejection, budget rejection, premature evaluation rejection, cancel and terminal state")
if __name__=="__main__":
    asyncio.run(main())
