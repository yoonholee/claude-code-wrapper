"""Tests for claude_wrapper."""

import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from claude_wrapper import (
    SessionResult,
    TOOLS_BASH,
    ToolCall,
    _clean_read_output,
    _count_read_lines,
    _slugify,
    build_command,
    load_skill,
    load_skills,
    log_session,
    parse_stream_events,
    run,
)

# --- Sample stream-json events ---

SAMPLE_ASSISTANT_TEXT = json.dumps(
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello! I'll read that file."}],
            "model": "claude-sonnet-4-20250514",
            "usage": {"input_tokens": 100, "output_tokens": 20},
        },
    }
)

SAMPLE_TOOL_USE_READ = json.dumps(
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_read1",
                    "name": "Read",
                    "input": {"file_path": "/tmp/test.py"},
                }
            ],
            "usage": {"input_tokens": 150, "output_tokens": 30},
        },
    }
)

SAMPLE_TOOL_RESULT_READ = json.dumps(
    {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_read1",
                    "content": "     1\u2192print('hello')\n     2\u2192print('world')",
                }
            ],
        },
    }
)

SAMPLE_TOOL_USE_EDIT = json.dumps(
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_edit1",
                    "name": "Edit",
                    "input": {
                        "file_path": "/tmp/test.py",
                        "old_string": "hello",
                        "new_string": "world\nfoo\nbar",
                    },
                }
            ],
            "usage": {"input_tokens": 200, "output_tokens": 40},
        },
    }
)

SAMPLE_TOOL_USE_WRITE = json.dumps(
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_write1",
                    "name": "Write",
                    "input": {"file_path": "/tmp/new_file.py", "content": "line1\nline2\nline3\n"},
                }
            ],
            "usage": {"input_tokens": 250, "output_tokens": 50},
        },
    }
)

SAMPLE_TOOL_USE_BASH = json.dumps(
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_bash1",
                    "name": "Bash",
                    "input": {"command": "cat /tmp/foo.py"},
                }
            ],
            "usage": {"input_tokens": 50, "output_tokens": 10},
        },
    }
)

SAMPLE_TOOL_USE_GLOB = json.dumps(
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_glob1",
                    "name": "Glob",
                    "input": {"pattern": "**/*.py"},
                }
            ],
            "usage": {"input_tokens": 50, "output_tokens": 10},
        },
    }
)

SAMPLE_TOOL_RESULT_ERROR = json.dumps(
    {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_bash1",
                    "content": "command not found",
                    "is_error": True,
                }
            ],
        },
    }
)

SAMPLE_RESULT = json.dumps(
    {
        "type": "result",
        "result": "Done!",
        "session_id": "sess_abc123",
        "is_error": False,
        "total_cost_usd": 0.05,
        "num_turns": 3,
        "usage": {"input_tokens": 500, "output_tokens": 100},
    }
)


def make_stream(*events):
    return "\n".join(events) + "\n"


# --- helpers ---


class TestHelpers:
    def test_slugify(self):
        assert _slugify("What is 2 + 2?") == "what-is-2-2"
        assert _slugify("Read claude_wrapper.py and count") == "read-claudewrapperpy-and-count"
        assert _slugify("") == "run"

    def test_clean_read_output(self):
        raw = "     1\u2192print('hello')\n     2\u2192print('world')"
        assert _clean_read_output(raw) == "print('hello')\nprint('world')"

    def test_clean_read_output_passthrough(self):
        assert _clean_read_output("no prefix here") == "no prefix here"

    def test_count_read_lines(self):
        raw = "     1\u2192line1\n     2\u2192line2\n     3\u2192line3"
        assert _count_read_lines(raw) == 3

    def test_count_read_lines_empty(self):
        assert _count_read_lines("") == 0


# --- build_command ---


class TestBuildCommand:
    def test_basic(self):
        cmd = build_command("hello", model="sonnet")
        assert "claude" in cmd
        assert "--dangerously-skip-permissions" in cmd
        assert "--output-format" in cmd
        assert "stream-json" in cmd
        assert "--verbose" in cmd
        assert cmd[cmd.index("--model") + 1] == "sonnet"

    def test_allowed_tools_sets_both_flags(self):
        cmd = build_command("hi", allowed_tools=["Read", "Edit"])
        assert "--allowedTools" in cmd
        assert "--tools" in cmd
        assert cmd[cmd.index("--tools") + 1] == "Read,Edit"

    def test_explicit_tools_overrides(self):
        cmd = build_command("hi", allowed_tools=["Read"], tools=["Read", "Edit", "Bash"])
        assert cmd[cmd.index("--tools") + 1] == "Read,Edit,Bash"

    def test_no_tools_no_flags(self):
        cmd = build_command("hi")
        assert "--allowedTools" not in cmd
        assert "--tools" not in cmd

    def test_system_prompt(self):
        cmd = build_command("hi", system_prompt="Be concise")
        assert "--append-system-prompt" in cmd
        assert cmd[cmd.index("--append-system-prompt") + 1] == "Be concise"

    def test_no_system_prompt_no_flag(self):
        cmd = build_command("hi")
        assert "--append-system-prompt" not in cmd

    def test_disable_skills_default_true(self):
        cmd = build_command("hi")
        assert "--disable-slash-commands" in cmd

    def test_disable_skills_false(self):
        cmd = build_command("hi", disable_skills=False)
        assert "--disable-slash-commands" not in cmd

    def test_disable_mcp_default_true(self):
        cmd = build_command("hi")
        assert "--strict-mcp-config" in cmd

    def test_disable_mcp_false(self):
        cmd = build_command("hi", disable_mcp=False)
        assert "--strict-mcp-config" not in cmd

    def test_disallowed_tools(self):
        cmd = build_command("hi", disallowed_tools=["Agent", "NotebookEdit"])
        assert "--disallowedTools" in cmd
        idx = cmd.index("--disallowedTools")
        assert cmd[idx + 1] == "Agent"
        assert cmd[idx + 2] == "NotebookEdit"


# --- parse_stream_events ---


class TestParseStreamEvents:
    def test_text_only(self):
        stdout = make_stream(SAMPLE_ASSISTANT_TEXT, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.text == "Hello! I'll read that file."
        assert result.exit_code == 0
        assert len(result.tool_calls) == 0

    def test_tool_call_parsed(self):
        stdout = make_stream(SAMPLE_TOOL_USE_READ, SAMPLE_TOOL_RESULT_READ, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert len(result.tool_calls) == 1
        tc = result.tool_calls[0]
        assert tc.name == "Read"
        assert tc.input["file_path"] == "/tmp/test.py"
        assert tc.is_error is False

    def test_tool_error_tracked(self):
        stdout = make_stream(SAMPLE_TOOL_USE_BASH, SAMPLE_TOOL_RESULT_ERROR, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.tool_calls[0].is_error is True

    def test_files_read_stats(self):
        stdout = make_stream(SAMPLE_TOOL_USE_READ, SAMPLE_TOOL_RESULT_READ, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0, cwd="/tmp")
        assert "test.py" in result.files_read
        assert result.files_read["test.py"]["reads"] == 1
        assert result.files_read["test.py"]["lines"] == 2

    def test_files_read_absolute_when_no_cwd(self):
        stdout = make_stream(SAMPLE_TOOL_USE_READ, SAMPLE_TOOL_RESULT_READ, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0, cwd=None)
        assert "/tmp/test.py" in result.files_read

    def test_files_written_from_edit(self):
        stdout = make_stream(SAMPLE_TOOL_USE_EDIT, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0, cwd="/tmp")
        assert "test.py" in result.files_written
        assert result.files_written["test.py"]["lines_written"] == 3  # "world\nfoo\nbar"

    def test_files_written_from_write(self):
        stdout = make_stream(SAMPLE_TOOL_USE_WRITE, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0, cwd="/tmp")
        assert "new_file.py" in result.files_written
        assert result.files_written["new_file.py"]["lines_written"] == 4  # "line1\nline2\nline3\n"

    def test_non_read_tools_not_tracked_as_file_read(self):
        for event in (SAMPLE_TOOL_USE_BASH, SAMPLE_TOOL_USE_GLOB):
            stdout = make_stream(event, SAMPLE_RESULT)
            result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
            assert len(result.files_read) == 0

    def test_token_usage_from_result(self):
        stdout = make_stream(SAMPLE_ASSISTANT_TEXT, SAMPLE_TOOL_USE_READ, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.token_usage["input_tokens"] == 500
        assert result.token_usage["output_tokens"] == 100

    def test_token_usage_per_message_fallback(self):
        result_no_usage = json.dumps({"type": "result", "result": "ok", "session_id": "s1"})
        stdout = make_stream(SAMPLE_ASSISTANT_TEXT, result_no_usage)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.token_usage["input_tokens"] == 100
        assert result.token_usage["output_tokens"] == 20

    def test_session_id(self):
        stdout = make_stream(SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.session_id == "sess_abc123"

    def test_cost(self):
        stdout = make_stream(SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.cost_usd == 0.05

    def test_empty_stdout(self):
        result = parse_stream_events("", "test", "sonnet", 1.0, 1)
        assert result.text == ""
        assert result.exit_code == 1
        assert len(result.tool_calls) == 0

    def test_malformed_json_skipped(self):
        stdout = "not json\n" + SAMPLE_RESULT + "\n"
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.session_id == "sess_abc123"

    def test_multiple_text_blocks(self):
        text1 = json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Part 1. "}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            }
        )
        text2 = json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Part 2."}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            }
        )
        stdout = make_stream(text1, text2, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.text == "Part 1. Part 2."

    def test_mixed_text_and_tool(self):
        mixed = json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me read that."},
                        {
                            "type": "tool_use",
                            "id": "toolu_m1",
                            "name": "Read",
                            "input": {"file_path": "/tmp/x.py"},
                        },
                    ],
                    "usage": {"input_tokens": 50, "output_tokens": 25},
                },
            }
        )
        stdout = make_stream(mixed, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0, cwd="/tmp")
        assert "Let me read that." in result.text
        assert len(result.tool_calls) == 1
        assert "x.py" in result.files_read

    def test_raw_events_stored(self):
        stdout = make_stream(SAMPLE_ASSISTANT_TEXT, SAMPLE_RESULT)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert len(result.raw_events) == 2

    def test_duration(self):
        result = parse_stream_events(make_stream(SAMPLE_RESULT), "test", "sonnet", 3.14, 0)
        assert result.duration_seconds == 3.14

    def test_cache_tokens(self):
        cached = json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "cache_creation_input_tokens": 1000,
                        "cache_read_input_tokens": 500,
                    },
                },
            }
        )
        result_no_usage = json.dumps({"type": "result", "result": "ok", "session_id": "s1"})
        stdout = make_stream(cached, result_no_usage)
        result = parse_stream_events(stdout, "test", "sonnet", 1.0, 0)
        assert result.token_usage.get("cache_creation_input_tokens") == 1000
        assert result.token_usage.get("cache_read_input_tokens") == 500


# --- log_session ---


class TestLogSession:
    def _make_result(self, **overrides):
        defaults = dict(
            prompt="test prompt",
            text="hello",
            tool_calls=[],
            files_read={},
            files_written={},
            token_usage={"input_tokens": 10, "output_tokens": 5},
            duration_seconds=1.0,
            model="sonnet",
            session_id="sess_123",
            exit_code=0,
            cost_usd=0.01,
            raw_events=[],
        )
        defaults.update(overrides)
        return SessionResult(**defaults)

    def test_run_dir_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_session(self._make_result(), tmpdir)
            dirs = list(Path(tmpdir).iterdir())
            assert len(dirs) == 1
            assert dirs[0].is_dir()

    def test_meta_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_session(self._make_result(prompt="what is 2+2", text="4"), tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            meta = json.loads((run_dir / "meta.json").read_text())
            assert meta["prompt"] == "what is 2+2"
            assert meta["model"] == "sonnet"
            assert "timestamp" in meta

    def test_response_md(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_session(self._make_result(text="The answer is 4."), tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            assert (run_dir / "response.md").read_text() == "The answer is 4."

    def test_no_response_md_when_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_session(self._make_result(text=""), tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            assert not (run_dir / "response.md").exists()

    def test_events_jsonl(self):
        events = [{"type": "assistant"}, {"type": "result"}]
        with tempfile.TemporaryDirectory() as tmpdir:
            log_session(self._make_result(raw_events=events), tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            lines = (run_dir / "events.jsonl").read_text().strip().split("\n")
            assert len(lines) == 2

    def test_tool_files(self):
        tc = ToolCall(
            name="Read", tool_id="t1",
            input={"file_path": "/tmp/foo.py"},
            output="     1\u2192print('hello')",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self._make_result(tool_calls=[tc], cwd="/tmp")
            result.cwd = "/tmp"
            log_session(result, tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            tool_file = run_dir / "tools" / "001_Read.txt"
            assert tool_file.exists()
            content = tool_file.read_text()
            assert "Read: foo.py" in content
            assert "print('hello')" in content
            # line-number prefix should be stripped
            assert "\u2192" not in content

    def test_files_read_in_meta(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fr = {"a.py": {"reads": 2, "lines": 100}, "b.py": {"reads": 1, "lines": 50}}
            log_session(self._make_result(files_read=fr), tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            meta = json.loads((run_dir / "meta.json").read_text())
            assert meta["files_read"]["a.py"]["reads"] == 2
            assert meta["files_read"]["b.py"]["lines"] == 50

    def test_files_written_in_meta(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fw = {"out.py": {"lines_written": 42}}
            log_session(self._make_result(files_written=fw), tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            meta = json.loads((run_dir / "meta.json").read_text())
            assert meta["files_written"]["out.py"]["lines_written"] == 42

    def test_dir_slug(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_session(self._make_result(prompt="What is 2 + 2?"), tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            assert "what-is-2" in run_dir.name

    def test_log_dir_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "sub" / "logs"
            log_session(self._make_result(), str(log_dir))
            assert log_dir.exists()

    def test_no_stderr_omitted(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self._make_result()
            result.stderr = ""
            log_session(result, tmpdir)
            run_dir = next(Path(tmpdir).iterdir())
            meta = json.loads((run_dir / "meta.json").read_text())
            assert "stderr" not in meta

    def test_write_tool_in_tmp(self):
        """Test Write tool tracking with /tmp paths."""
        content = "#!/usr/bin/env python3\nimport sys\nprint(sys.argv)\n"
        tc = ToolCall(
            name="Write", tool_id="t_w1",
            input={"file_path": "/tmp/abc123/script.py", "content": content},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self._make_result(
                tool_calls=[tc],
                files_written={"abc123/script.py": {"lines_written": 4}},
            )
            result.cwd = "/tmp"
            log_session(result, tmpdir)
            run_dir = next(Path(tmpdir).iterdir())

            # meta tracks write stats
            meta = json.loads((run_dir / "meta.json").read_text())
            assert "abc123/script.py" in meta["files_written"]
            assert meta["files_written"]["abc123/script.py"]["lines_written"] == 4

            # tool file is human-readable with full content
            tool_file = run_dir / "tools" / "001_Write.txt"
            assert tool_file.exists()
            txt = tool_file.read_text()
            assert "Write: abc123/script.py" in txt
            assert "import sys" in txt


# --- run ---


def _mock_popen(stdout="", returncode=0, stderr=""):
    """Create a mock Popen that yields stdout line-by-line."""
    from io import StringIO

    mock = MagicMock()
    mock.stdout = StringIO(stdout)
    mock.stderr = StringIO(stderr)
    mock.returncode = returncode
    mock.wait.return_value = returncode
    return mock


class TestRun:
    @patch("claude_wrapper.subprocess.Popen")
    def test_basic(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_ASSISTANT_TEXT, SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run("hello", log_dir=tmpdir, progress=False)
            assert result.text == "Hello! I'll read that file."
            assert result.model == "sonnet"

    @patch("claude_wrapper.subprocess.Popen")
    def test_defaults(self, mock_popen):
        """Default run() uses sonnet, allows tools, disables MCP+skills."""
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            run("test", log_dir=tmpdir, progress=False)
            cmd = mock_popen.call_args[0][0]
            assert cmd[cmd.index("--model") + 1] == "sonnet"
            assert "--allowedTools" in cmd
            assert "--tools" in cmd
            assert "--strict-mcp-config" in cmd
            assert "--disable-slash-commands" in cmd

    @patch("claude_wrapper.subprocess.Popen")
    def test_custom_model(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            run("test", model="opus", log_dir=tmpdir, progress=False)
            cmd = mock_popen.call_args[0][0]
            assert cmd[cmd.index("--model") + 1] == "opus"

    @patch("claude_wrapper.subprocess.Popen")
    def test_cwd_forwarded(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            run("test", cwd="/some/dir", log_dir=tmpdir, progress=False)
            assert mock_popen.call_args[1]["cwd"] == "/some/dir"

    @patch("claude_wrapper.subprocess.Popen")
    def test_error_exit(self, mock_popen):
        mock_popen.return_value = _mock_popen("", returncode=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            assert run("fail", log_dir=tmpdir, progress=False).exit_code == 1

    @patch("claude_wrapper.subprocess.Popen")
    def test_log_dir_created(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            run("test", log_dir=tmpdir, progress=False)
            run_dirs = list(Path(tmpdir).iterdir())
            assert len(run_dirs) == 1
            assert (run_dirs[0] / "meta.json").exists()

    @patch("claude_wrapper.subprocess.Popen")
    def test_stdin_devnull(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            run("test", log_dir=tmpdir, progress=False)
            import subprocess as sp

            assert mock_popen.call_args[1].get("stdin") == sp.DEVNULL

    @patch("claude_wrapper.subprocess.Popen")
    def test_command_logged(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run("test", log_dir=tmpdir, progress=False)
            assert "claude" in result.command

    @patch("claude_wrapper.subprocess.Popen")
    def test_stderr_logged(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT), stderr="warn: something")
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run("test", log_dir=tmpdir, progress=False)
            assert "warn: something" in result.stderr

    @patch("claude_wrapper.subprocess.Popen")
    def test_api_key_stripped(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            run("test", log_dir=tmpdir, progress=False)
            env = mock_popen.call_args[1]["env"]
            assert "ANTHROPIC_API_KEY" not in env

    @patch("claude_wrapper.subprocess.Popen")
    def test_claude_missing(self, mock_popen):
        mock_popen.side_effect = FileNotFoundError("No such file or directory: 'claude'")
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run("test", log_dir=tmpdir, progress=False)
            assert result.exit_code == 127
            assert "claude" in result.stderr

    @patch("claude_wrapper.subprocess.Popen")
    def test_write_to_tmp_tracked(self, mock_popen):
        """Verify Write tool calls to /tmp/HASH paths are tracked correctly."""
        write_event = json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_w1",
                            "name": "Write",
                            "input": {
                                "file_path": "/tmp/a1b2c3/output.py",
                                "content": "import os\nprint(os.getcwd())\n",
                            },
                        }
                    ],
                    "usage": {"input_tokens": 50, "output_tokens": 20},
                },
            }
        )
        write_result = json.dumps(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_w1",
                            "content": "File written successfully.",
                        }
                    ],
                },
            }
        )
        mock_popen.return_value = _mock_popen(make_stream(write_event, write_result, SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run("write a script", cwd="/tmp/a1b2c3", log_dir=tmpdir, progress=False)
            assert "output.py" in result.files_written
            assert result.files_written["output.py"]["lines_written"] == 3

            # Check log directory structure
            run_dir = next(Path(tmpdir).iterdir())
            tool_file = run_dir / "tools" / "001_Write.txt"
            assert tool_file.exists()
            txt = tool_file.read_text()
            assert "Write: output.py" in txt
            assert "import os" in txt

    @patch("claude_wrapper.subprocess.Popen")
    def test_progress_callback(self, mock_popen):
        """Verify progress callback fires for each tool_use event."""
        mock_popen.return_value = _mock_popen(
            make_stream(SAMPLE_TOOL_USE_READ, SAMPLE_TOOL_RESULT_READ, SAMPLE_RESULT)
        )
        events_seen = []
        with tempfile.TemporaryDirectory() as tmpdir:
            run(
                "test",
                log_dir=tmpdir,
                progress=lambda event, tcs: events_seen.append((event.get("type"), len(tcs))),
            )
        # Should have seen assistant (with tool_use), user (tool_result), result
        assert any(t == "assistant" for t, _ in events_seen)
        # After the assistant event, tool_calls should have 1 entry
        assistant_counts = [n for t, n in events_seen if t == "assistant"]
        assert assistant_counts[-1] == 1


# --- Skills ---


class TestLoadSkill:
    def test_existing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            f = Path(tmpdir) / "test.md"
            f.write_text("# My Skill\nDo something.")
            assert "My Skill" in load_skill(str(f))

    def test_missing(self):
        assert load_skill("/nonexistent/skill.md") is None


class TestLoadSkills:
    def test_by_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            f = Path(tmpdir) / "greet.md"
            f.write_text("Say howdy.")
            loaded = load_skills([str(f)])
            assert len(loaded) == 1
            assert loaded[0]["name"] == "greet"
            assert "howdy" in loaded[0]["content"]

    def test_by_name_skill_md(self):
        """Standard format: skill_dir/<name>/SKILL.md"""
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "skills"
            (skill_dir / "summarize").mkdir(parents=True)
            (skill_dir / "summarize" / "SKILL.md").write_text("Summarize files.")
            loaded = load_skills(["summarize"], skill_dir=str(skill_dir))
            assert len(loaded) == 1
            assert loaded[0]["name"] == "summarize"
            assert "Summarize" in loaded[0]["content"]

    def test_by_name_legacy(self):
        """Legacy format: skill_dir/<name>.md"""
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "skills"
            skill_dir.mkdir()
            (skill_dir / "summarize.md").write_text("Summarize files.")
            loaded = load_skills(["summarize"], skill_dir=str(skill_dir))
            assert len(loaded) == 1
            assert loaded[0]["name"] == "summarize"

    def test_by_name_skill_md_over_legacy(self):
        """SKILL.md format takes priority over legacy .md"""
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "skills"
            (skill_dir / "summarize").mkdir(parents=True)
            (skill_dir / "summarize" / "SKILL.md").write_text("New format.")
            (skill_dir / "summarize.md").write_text("Old format.")
            loaded = load_skills(["summarize"], skill_dir=str(skill_dir))
            assert len(loaded) == 1
            assert "New format" in loaded[0]["content"]

    def test_dir_with_skill_md(self):
        """Directory passed as path with SKILL.md loads only that file"""
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "myskill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("The skill content.")
            (skill_dir / "other.md").write_text("Should be ignored.")
            loaded = load_skills([str(skill_dir)])
            assert len(loaded) == 1
            assert loaded[0]["name"] == "myskill"
            assert "The skill content" in loaded[0]["content"]

    def test_dir_without_skill_md(self):
        """Directory without SKILL.md loads all .md files (legacy)"""
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "skills"
            skill_dir.mkdir()
            (skill_dir / "a.md").write_text("Skill A")
            (skill_dir / "b.md").write_text("Skill B")
            (skill_dir / "not_a_skill.txt").write_text("ignored")
            loaded = load_skills([str(skill_dir)])
            assert len(loaded) == 2
            names = {s["name"] for s in loaded}
            assert names == {"a", "b"}

    def test_missing_name_skipped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            loaded = load_skills(["nonexistent"], skill_dir=tmpdir)
            assert len(loaded) == 0


class TestRunWithSkills:
    @patch("claude_wrapper.subprocess.Popen")
    def test_skill_path(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_file = Path(tmpdir) / "greet.md"
            skill_file.write_text("Always say howdy.")
            with tempfile.TemporaryDirectory() as logdir:
                result = run("test", skill_path=str(skill_file), log_dir=logdir, progress=False)
                cmd = mock_popen.call_args[0][0]
                assert "--append-system-prompt" in cmd
                sp_idx = cmd.index("--append-system-prompt")
                assert "howdy" in cmd[sp_idx + 1]
                assert result.skill is not None
                assert result.skill[0]["name"] == "greet"

    @patch("claude_wrapper.subprocess.Popen")
    def test_skills_list(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "a.md").write_text("Skill A")
            (Path(tmpdir) / "b.md").write_text("Skill B")
            with tempfile.TemporaryDirectory() as logdir:
                result = run(
                    "test",
                    skills=[str(Path(tmpdir) / "a.md"), str(Path(tmpdir) / "b.md")],
                    log_dir=logdir,
                    progress=False,
                )
                assert len(result.skill) == 2

    @patch("claude_wrapper.subprocess.Popen")
    def test_no_skill_null(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run("test", log_dir=tmpdir, progress=False)
            assert result.skill is None

    @patch("claude_wrapper.subprocess.Popen")
    def test_skill_in_log(self, mock_popen):
        mock_popen.return_value = _mock_popen(make_stream(SAMPLE_RESULT))
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_file = Path(tmpdir) / "x.md"
            skill_file.write_text("Do X.")
            with tempfile.TemporaryDirectory() as logdir:
                run("test", skill_path=str(skill_file), log_dir=logdir, progress=False)
                run_dir = next(Path(logdir).iterdir())
                meta = json.loads((run_dir / "meta.json").read_text())
                assert meta["skill"][0]["name"] == "x"
                assert "Do X." in meta["skill"][0]["content"]
