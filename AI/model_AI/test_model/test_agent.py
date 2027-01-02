from pathlib import Path
import tempfile

import pytest

from AI.model_AI.agent import AgentTools, GeminiCodingAgent


def test_agent_tools_read_write_and_list():
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        tools = AgentTools(workspace)

        written = tools.write_file("src/example.py", "print('ok')\n")
        listed = tools.list_files("src")
        read = tools.read_file("src/example.py")

        assert written["bytes"] == 12
        assert listed["entries"][0]["name"] == "example.py"
        assert "print('ok')" in read["content"]


def test_agent_tools_reject_outside_workspace():
    with tempfile.TemporaryDirectory() as tmp:
        tools = AgentTools(tmp)
        with pytest.raises(PermissionError):
            tools.read_file("../outside.py")


def test_agent_tools_reject_destructive_command():
    with tempfile.TemporaryDirectory() as tmp:
        tools = AgentTools(tmp)
        with pytest.raises(PermissionError):
            tools.run_command("rm -rf test")


def test_agent_tools_search_and_multi_step_plan():
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        tools = AgentTools(workspace)
        tools.write_file("src/example.py", "def solve():\n    return 42\n")

        matches = tools.search_text(r"return 42", "src")
        plan = tools.update_plan(
            ["Inspect code", "Implement fix", "Run tests"],
            active_step=0,
        )
        initial_statuses = [step["status"] for step in plan["plan"]]
        completed = tools.complete_plan_step(1)

        assert matches["matches"][0]["line"] == 2
        assert initial_statuses == ["in_progress", "pending", "pending"]
        assert completed["plan"][0]["status"] == "done"
        assert completed["plan"][1]["status"] == "in_progress"


def test_agent_rejects_nonpositive_tool_round_budget():
    agent = GeminiCodingAgent.__new__(GeminiCodingAgent)

    with pytest.raises(ValueError, match="max_tool_rounds"):
        agent._run_contents([], max_tool_rounds=0)
