"""MCP server exposing the HR database and policy search as tools.

Run: python3 mcp_server.py        (the agent connects over stdio when USE_MCP=1)
"""
from mcp.server.mcpserver import MCPServer

import app

server = MCPServer("hr-helpdesk")


@server.tool()
def search_policy(query: str, k: int = 4) -> dict:
    """Search HR and IT policy documents. Returns matching sections with citations."""
    return app.search_policy(query, k)


@server.tool()
def get_employee(emp_id: str) -> dict:
    """Look up an employee by id (for example E102): name, department, manager, joining date."""
    return app.get_employee(emp_id)


@server.tool()
def get_leave_balance(emp_id: str) -> dict:
    """Leave balance for an employee id: annual, sick and casual days remaining."""
    return app.get_leave_balance(emp_id)


if __name__ == "__main__":
    app.init_db()
    app.store()
    server.run()
