import os
import tempfile
import unittest

from coding_agent import tools


class ReadFileTest(unittest.TestCase):
    def test_returns_file_contents(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hello.txt")
            with open(path, "w") as f:
                f.write("line one\nline two\n")

            self.assertEqual(tools.read_file(path), "line one\nline two\n")

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            tools.read_file("/no/such/file/anywhere.txt")


class WriteFileTest(unittest.TestCase):
    def test_creates_file_with_content(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.txt")

            result = tools.write_file(path, "data here")

            with open(path) as f:
                self.assertEqual(f.read(), "data here")
            self.assertIn("out.txt", result)

    def test_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "nested", "deep", "out.txt")

            tools.write_file(path, "x")

            self.assertTrue(os.path.exists(path))

    def test_overwrites_existing_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.txt")
            tools.write_file(path, "first")

            tools.write_file(path, "second")

            with open(path) as f:
                self.assertEqual(f.read(), "second")


class ListDirTest(unittest.TestCase):
    def test_lists_entries_with_dir_markers(self):
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "subdir"))
            with open(os.path.join(d, "file.txt"), "w") as f:
                f.write("")

            listing = tools.list_dir(d)

            self.assertIn("file.txt", listing)
            self.assertIn("subdir/", listing)

    def test_missing_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            tools.list_dir("/no/such/directory/anywhere")

    def test_path_that_is_a_file_raises(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "file.txt")
            with open(path, "w") as f:
                f.write("")

            with self.assertRaises(NotADirectoryError):
                tools.list_dir(path)


class RunCommandTest(unittest.TestCase):
    def test_captures_stdout_and_zero_exit(self):
        result = tools.run_command("echo hello")

        self.assertIn("hello", result)
        self.assertIn("Exit code: 0", result)

    def test_captures_stderr_and_nonzero_exit(self):
        result = tools.run_command("echo oops >&2; exit 3")

        self.assertIn("oops", result)
        self.assertIn("Exit code: 3", result)

    def test_timeout_raises(self):
        with self.assertRaises(Exception):
            tools.run_command("sleep 5", timeout=0.1)


class ExecuteToolTest(unittest.TestCase):
    def test_dispatches_read_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.txt")
            tools.write_file(path, "content")

            output, is_error = tools.execute_tool("read_file", {"path": path})

            self.assertEqual(output, "content")
            self.assertFalse(is_error)

    def test_unknown_tool_returns_error(self):
        output, is_error = tools.execute_tool("frobnicate", {})

        self.assertTrue(is_error)
        self.assertIn("frobnicate", output)

    def test_missing_parameter_returns_error_not_raise(self):
        output, is_error = tools.execute_tool("read_file", {})

        self.assertTrue(is_error)
        self.assertIn("path", output)

    def test_tool_failure_returns_error_string(self):
        output, is_error = tools.execute_tool("read_file", {"path": "/no/such/file.xyz"})

        self.assertTrue(is_error)
        self.assertTrue(len(output) > 0)

    def test_nonzero_exit_command_is_not_a_tool_error(self):
        # A command that runs but exits non-zero is informative, not a tool failure.
        output, is_error = tools.execute_tool("run_command", {"command": "exit 1"})

        self.assertFalse(is_error)
        self.assertIn("Exit code: 1", output)


class ToolSchemasTest(unittest.TestCase):
    def test_schemas_cover_all_four_tools(self):
        names = {schema["name"] for schema in tools.TOOL_SCHEMAS}

        self.assertEqual(names, {"read_file", "write_file", "list_dir", "run_command"})

    def test_each_schema_has_required_anthropic_fields(self):
        for schema in tools.TOOL_SCHEMAS:
            self.assertIn("name", schema)
            self.assertIn("description", schema)
            self.assertIn("input_schema", schema)
            self.assertEqual(schema["input_schema"]["type"], "object")


if __name__ == "__main__":
    unittest.main()
