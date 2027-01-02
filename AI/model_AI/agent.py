from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable


class AgentTools:
    """Công cụ đọc/ghi/chạy lệnh an toàn, giới hạn trong thư mục làm việc."""

    ALLOWED_COMMANDS = {
        "python",
        "python3",
        "pytest",
        "pip",
        "ruff",
        "mypy",
        "git",
        "npm",
        "npx",
        "node",
        "ls",
        "cat",
        "grep",
        "find",
    }

    DENIED_COMMANDS = {
        "rm",
        "rmdir",
        "sudo",
        "su",
        "chmod",
        "chown",
        "curl",
        "wget",
        "kill",
        "shutdown",
        "reboot",
    }

    def __init__(self, workspace: str | Path):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.plan: list[dict[str, str]] = []

    def _safe_path(self, path: str) -> Path:
        target = (self.workspace / path).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise PermissionError(f"Đường dẫn nằm ngoài workspace: {path}")
        return target

    def list_files(self, path: str = ".") -> dict[str, Any]:
        target = self._safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Không phải thư mục: {path}")

        entries = []
        for item in sorted(target.iterdir(), key=lambda p: p.name):
            if item.name.startswith(".") or item.name in {"__pycache__", ".venv"}:
                continue
            entries.append(
                {
                    "name": item.name,
                    "type": "directory" if item.is_dir() else "file",
                }
            )
        return {"path": str(target.relative_to(self.workspace)), "entries": entries}

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> dict[str, Any]:
        target = self._safe_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")
        if target.stat().st_size > 2_000_000:
            raise ValueError("File quá lớn để đọc qua agent (tối đa 2 MB).")

        lines = target.read_text(encoding="utf-8").splitlines()
        start_index = max(start - 1, 0)
        end_index = len(lines) if end is None else min(end, len(lines))
        selected = "\n".join(
            f"{number}: {line}"
            for number, line in enumerate(lines[start_index:end_index], start=start_index + 1)
        )
        return {"path": path, "start": start_index + 1, "content": selected}

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        target = self._safe_path(path)
        if target == self.workspace:
            raise PermissionError("Không thể ghi đè thư mục workspace.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": str(target.relative_to(self.workspace)), "bytes": len(content.encode("utf-8"))}

    def run_command(
        self,
        command: str,
        timeout_seconds: int = 60,
        max_output_chars: int = 12_000,
    ) -> dict[str, Any]:
        parts = shlex.split(command)
        if not parts:
            raise ValueError("Lệnh rỗng.")

        executable = Path(parts[0]).name
        if executable in self.DENIED_COMMANDS:
            raise PermissionError(f"Lệnh bị từ chối: {executable}")
        if executable not in self.ALLOWED_COMMANDS:
            raise PermissionError(
                f"Lệnh không nằm trong danh sách cho phép: {executable}"
            )

        completed = subprocess.run(
            parts,
            cwd=self.workspace,
            capture_output=True,
            text=True,
            timeout=max(1, min(timeout_seconds, 300)),
            check=False,
        )
        output = completed.stdout + completed.stderr
        if len(output) > max_output_chars:
            output = output[:max_output_chars] + "\n...[output đã được rút gọn]..."
        return {
            "command": command,
            "exit_code": completed.returncode,
            "output": output,
        }

    def search_text(
        self,
        pattern: str,
        path: str = ".",
        max_results: int = 100,
    ) -> dict[str, Any]:
        """Tìm nội dung theo regex trong các file văn bản của workspace."""
        target = self._safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Không tìm thấy đường dẫn: {path}")

        regex = re.compile(pattern)
        files = [target] if target.is_file() else [
            item
            for item in target.rglob("*")
            if item.is_file()
            and not any(
                excluded in item.parts
                for excluded in ("__pycache__", ".git", ".venv")
            )
        ]

        matches: list[dict[str, Any]] = []
        for file_path in files:
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError):
                continue
            for line_number, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(
                        {
                            "path": str(file_path.relative_to(self.workspace)),
                            "line": line_number,
                            "content": line[:500],
                        }
                    )
                    if len(matches) >= max(1, min(max_results, 500)):
                        return {"pattern": pattern, "matches": matches}
        return {"pattern": pattern, "matches": matches}

    def update_plan(
        self,
        steps: list[str],
        active_step: int = 0,
    ) -> dict[str, Any]:
        """Cập nhật kế hoạch nhiều bước cho phiên làm việc hiện tại."""
        if not steps:
            raise ValueError("Kế hoạch không được rỗng.")
        if not 0 <= active_step < len(steps):
            raise ValueError("active_step nằm ngoài danh sách bước.")

        self.plan = [
            {
                "step": str(index + 1),
                "title": title,
                "status": "in_progress" if index == active_step else "pending",
            }
            for index, title in enumerate(steps)
        ]
        return {"plan": self.plan}

    def complete_plan_step(self, step_number: int) -> dict[str, Any]:
        """Đánh dấu một bước hoàn thành và kích hoạt bước kế tiếp."""
        if not 1 <= step_number <= len(self.plan):
            raise ValueError("Số bước không hợp lệ.")

        self.plan[step_number - 1]["status"] = "done"
        next_index = next(
            (
                index
                for index, step in enumerate(self.plan)
                if step["status"] == "pending"
            ),
            None,
        )
        if next_index is not None:
            self.plan[next_index]["status"] = "in_progress"
        return {"plan": self.plan}

    def get_plan(self) -> dict[str, Any]:
        return {"plan": self.plan}

    def git_diff(self, path: str = ".") -> dict[str, Any]:
        """Lấy diff thay đổi trong workspace mà không thay đổi repository."""
        target = self._safe_path(path)
        return self.run_command(
            f"git --no-pager diff -- {shlex.quote(str(target.relative_to(self.workspace)))}",
            timeout_seconds=30,
            max_output_chars=20_000,
        )

    def registry(self) -> dict[str, Callable[..., dict[str, Any]]]:
        return {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "write_file": self.write_file,
            "run_command": self.run_command,
            "search_text": self.search_text,
            "update_plan": self.update_plan,
            "complete_plan_step": self.complete_plan_step,
            "get_plan": self.get_plan,
            "git_diff": self.git_diff,
        }


class GeminiCodingAgent:
    """Agent giải bài toán qua lập kế hoạch, công cụ và kiểm chứng bằng Gemini."""

    SYSTEM_PROMPT = """Bạn là trợ lý AI giải quyết vấn đề trong workspace được cấp.
Bạn có thể hỗ trợ thuật toán, toán học, lập trình và phân tích dữ liệu/ML; không tự
nhận là đã huấn luyện lại trọng số của mô hình nền.

Quy trình:
- Xác định mục tiêu, đầu vào/đầu ra, ràng buộc và tiêu chí thành công; phân biệt dữ
  kiện quan sát được với giả định.
- Với bài toán lớn, dùng update_plan tạo 3-6 bước và cập nhật tiến độ bằng
  complete_plan_step. Với yêu cầu nhỏ, giải trực tiếp.
- Với bài toán lập trình, đọc mã và kiểm thử liên quan trước khi sửa; thay đổi tối
  thiểu, chạy kiểm thử phù hợp và xử lý lỗi quan sát được.
- Với toán/thuật toán, trình bày cách giải ngắn gọn, kiểm tra trường hợp biên; dùng
  Python khi phép tính hoặc mô phỏng cần được xác minh.
- Với dữ liệu/ML, kiểm tra nguồn và nhãn dữ liệu, tránh rò rỉ giữa train/test, dùng
  metric phù hợp và phân biệt dữ liệu tổng hợp với dữ liệu thực.
- Chỉ khẳng định đã chạy, đo hoặc sửa điều gì khi kết quả công cụ xác nhận điều đó.
  Báo rõ giới hạn, giả định và các bước chưa thể kiểm chứng.

Chỉ thao tác trong workspace. Không xóa file, không chạy lệnh phá hoại và không
truy cập hệ thống ngoài workspace. Trước khi sửa lớn, kiểm tra phạm vi bằng
git_diff/search_text. Nếu yêu cầu mơ hồ hoặc có nhiều lựa chọn ảnh hưởng đáng kể,
hãy hỏi lại thay vì tự quyết định."""

    def __init__(
        self,
        workspace: str | Path,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
    ):
        self.tools = AgentTools(workspace)
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.client: Any = None
        self.types: Any = None

        if not self.api_key:
            raise RuntimeError(
                "Thiếu GEMINI_API_KEY. Đặt biến môi trường trước khi chạy agent."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu google-genai. Cài bằng: pip install google-genai"
            ) from exc

        self.client = genai.Client(api_key=self.api_key)
        self.types = types

    def _tool_declarations(self) -> list[Any]:
        return [
            self.types.Tool(
                function_declarations=[
                    self.types.FunctionDeclaration(
                        name="list_files",
                        description="Liệt kê file/thư mục trong workspace.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "default": "."}
                            },
                        },
                    ),
                    self.types.FunctionDeclaration(
                        name="read_file",
                        description="Đọc một đoạn file có đánh số dòng.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "start": {"type": "integer", "default": 1},
                                "end": {"type": "integer"},
                            },
                            "required": ["path"],
                        },
                    ),
                    self.types.FunctionDeclaration(
                        name="write_file",
                        description="Tạo hoặc cập nhật một file trong workspace.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["path", "content"],
                        },
                    ),
                    self.types.FunctionDeclaration(
                        name="run_command",
                        description="Chạy lệnh phát triển trong danh sách cho phép.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "command": {"type": "string"},
                                "timeout_seconds": {"type": "integer", "default": 60},
                                "max_output_chars": {"type": "integer", "default": 12000},
                            },
                            "required": ["command"],
                        },
                    ),
                    self.types.FunctionDeclaration(
                        name="search_text",
                        description="Tìm regex trong file của workspace.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "pattern": {"type": "string"},
                                "path": {"type": "string", "default": "."},
                                "max_results": {"type": "integer", "default": 100},
                            },
                            "required": ["pattern"],
                        },
                    ),
                    self.types.FunctionDeclaration(
                        name="update_plan",
                        description="Tạo kế hoạch nhiều bước và đặt bước đang làm.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "steps": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "active_step": {"type": "integer", "default": 0},
                            },
                            "required": ["steps"],
                        },
                    ),
                    self.types.FunctionDeclaration(
                        name="complete_plan_step",
                        description="Đánh dấu một bước đã hoàn thành.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "step_number": {"type": "integer"},
                            },
                            "required": ["step_number"],
                        },
                    ),
                    self.types.FunctionDeclaration(
                        name="get_plan",
                        description="Xem trạng thái kế hoạch hiện tại.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {},
                        },
                    ),
                    self.types.FunctionDeclaration(
                        name="git_diff",
                        description="Xem diff thay đổi cho một file hoặc thư mục.",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "default": "."},
                            },
                        },
                    ),
                ]
            )
        ]

    def run(self, prompt: str, max_tool_rounds: int = 12) -> str:
        """Chạy một lượt yêu cầu độc lập."""
        return self._run_contents(
            contents=[
                self.types.Content(
                    role="user",
                    parts=[self.types.Part.from_text(text=prompt)],
                )
            ],
            max_tool_rounds=max_tool_rounds,
        )

    def chat(
        self,
        max_tool_rounds: int = 12,
        verbose: bool = True,
    ) -> None:
        """Chat tương tác, giữ lịch sử hội thoại trong phiên hiện tại."""
        contents: list[Any] = []
        print("\nAI Problem-Solving Agent đã sẵn sàng.")
        print(
            "Nhập bài toán hoặc yêu cầu. Gõ 'exit', 'quit' hoặc 'thoát' để kết thúc.\n"
        )

        while True:
            try:
                prompt = input("Bạn > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nĐã kết thúc chat.")
                break

            if prompt.lower() in {"exit", "quit", "thoát"}:
                print("Đã kết thúc chat.")
                break
            if not prompt:
                continue

            contents.append(
                self.types.Content(
                    role="user",
                    parts=[self.types.Part.from_text(text=prompt)],
                )
            )
            try:
                answer = self._run_contents(
                    contents,
                    max_tool_rounds=max_tool_rounds,
                    verbose=verbose,
                )
                print(f"\nAgent > {answer}\n")
            except Exception as exc:
                print(f"\nLỗi: {type(exc).__name__}: {exc}\n")

    def _run_contents(
        self,
        contents: list[Any],
        max_tool_rounds: int = 12,
        verbose: bool = False,
    ) -> str:
        """Chạy vòng agent cho một danh sách hội thoại."""
        if max_tool_rounds < 1:
            raise ValueError("max_tool_rounds phải từ 1 trở lên.")
        registry = self.tools.registry()

        for _ in range(max_tool_rounds):
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=self.types.GenerateContentConfig(
                    system_instruction=self.SYSTEM_PROMPT,
                    tools=self._tool_declarations(),
                ),
            )

            function_calls = getattr(response, "function_calls", None)
            candidates = getattr(response, "candidates", None)
            candidate_content = candidates[0].content if candidates else None
            if not function_calls:
                answer = getattr(response, "text", None)
                if not answer:
                    raise RuntimeError("Gemini trả về phản hồi rỗng.")
                if candidate_content is not None:
                    contents.append(candidate_content)
                return answer

            if candidate_content is None:
                raise RuntimeError("Gemini yêu cầu công cụ nhưng không trả về candidate.")
            contents.append(candidate_content)
            function_parts = []

            for call in function_calls:
                name = call.name
                arguments = dict(call.args or {})
                if name not in registry:
                    result = {"error": f"Công cụ không được hỗ trợ: {name}"}
                else:
                    try:
                        result = registry[name](**arguments)
                    except Exception as exc:
                        result = {"error": f"{type(exc).__name__}: {exc}"}

                if verbose:
                    print(
                        f"[Tool] {name} "
                        f"{json.dumps(arguments, ensure_ascii=False)}"
                    )
                    print(
                        f"[Kết quả] "
                        f"{json.dumps(result, ensure_ascii=False)[:3000]}"
                    )

                function_parts.append(
                    self.types.Part.from_function_response(
                        name=name,
                        response={"result": json.dumps(result, ensure_ascii=False)},
                    )
                )

            contents.append(
                self.types.Content(role="tool", parts=function_parts)
            )

        return "Agent đã đạt giới hạn vòng công cụ. Hãy chia nhỏ yêu cầu hoặc tăng --max-rounds."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Agent giải bài toán bằng Gemini và công cụ kiểm chứng."
    )
    parser.add_argument("prompt", nargs="*", help="Yêu cầu lập trình.")
    parser.add_argument("--prompt", dest="prompt_option", help="Yêu cầu lập trình.")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Mở chế độ chat tương tác nhiều lượt.",
    )
    parser.add_argument(
        "--quiet-tools",
        action="store_true",
        help="Ẩn kết quả chi tiết của từng công cụ trong chế độ chat.",
    )
    parser.add_argument(
        "--workspace",
        default=str(Path(__file__).resolve().parents[1]),
        help="Thư mục workspace mà agent được phép truy cập (mặc định: AI/).",
    )
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--max-rounds", type=int, default=12)
    args = parser.parse_args()
    if args.max_rounds < 1:
        parser.error("--max-rounds phải từ 1 trở lên.")
    return args


def main() -> None:
    args = parse_args()
    prompt = args.prompt_option or " ".join(args.prompt).strip()
    if not args.chat and not prompt:
        raise SystemExit(
            "Hãy truyền yêu cầu, ví dụ:\n"
            'python agent.py "Thêm unit test cho data.py"'
        )

    agent = GeminiCodingAgent(
        workspace=args.workspace,
        model=args.model,
    )
    if args.chat:
        agent.chat(
            max_tool_rounds=args.max_rounds,
            verbose=not args.quiet_tools,
        )
        return

    print(agent.run(prompt, max_tool_rounds=args.max_rounds))


if __name__ == "__main__":
    main()
