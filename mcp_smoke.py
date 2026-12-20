import asyncio
import sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).with_name('rl_mcp.py'))])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert {t.name for t in tools.tools} == {'compare_tactics', 'list_models', 'start_training', 'get_training_status', 'list_experiments', 'stop_training', 'evaluate_model'}
            for group, expected in {'all': (135,114,97,-17), 'queen-mate-1': (60,45,37,-8), 'rook-mate-1': (63,56,47,-9), 'queen-mate-2': (7,8,9,1), 'rook-mate-2': (5,5,4,-1)}.items():
                r = await session.call_tool('compare_tactics', {'stratum': group})
                assert not r.isError, r.content
                d = r.structuredContent
                assert tuple(d['checkpoints'][n]['forced_hits'] for n in ('initial','parent','candidate')) + (d['candidate_minus_parent'],) == expected
                assert d['regained'] - d['lost'] == expected[-1]
                print(group, 'lost:', d['lost'], 'regained:', d['regained'])
            assert (await session.call_tool('compare_tactics', {'stratum':'horse'})).isError
            r = await session.call_tool('list_models', {})
            assert not r.isError and r.content, r
    print('PASS: MCP discovery, five replay slices, paired counts, invalid input, model registry')

if __name__ == '__main__':
    asyncio.run(main())
