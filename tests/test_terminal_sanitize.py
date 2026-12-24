"""
Regression tests for terminal control character sanitization.

Untrusted metadata read from scanned files (email headers, profile usernames)
must not be able to emit terminal escape sequences when printed.
"""

import argparse
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepguard.main import cmd_scan_email
from deepguard.utils import sanitize_terminal


class TestSanitizeTerminal(unittest.TestCase):
    def test_removes_osc_sequence(self):
        self.assertEqual(sanitize_terminal("ok\x1b]0;pwned\x07done"), "okdone")

    def test_removes_csi_sequence(self):
        self.assertEqual(sanitize_terminal("a\x1b[2Jb"), "ab")

    def test_removes_c1_controls(self):
        self.assertEqual(sanitize_terminal("a\x9bb"), "ab")

    def test_preserves_printable_text_newlines_and_tabs(self):
        self.assertEqual(sanitize_terminal("line1\nline2\tcol"), "line1\nline2\tcol")

    def test_converts_non_string_values(self):
        self.assertEqual(sanitize_terminal(42), "42")
        self.assertEqual(sanitize_terminal(None), "")

    def test_leaves_normal_subject_intact(self):
        self.assertEqual(sanitize_terminal("Invoice attached: Q3 2026"), "Invoice attached: Q3 2026")


class TestScanEmailSanitizesOutput(unittest.TestCase):
    def test_escaped_headers_do_not_reach_terminal(self):
        eml = (
            "From: attacker@example.com\n"
            "Subject: Invoice\x1b]0;pwned\x07 attached\n"
            "\n"
            "Hello, please click http://example.com/ to verify your account.\n"
        )
        fd, path = tempfile.mkstemp(suffix=".eml")
        os.close(fd)
        try:
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(eml)

            buf = io.StringIO()
            with redirect_stdout(buf):
                cmd_scan_email(argparse.Namespace(input=path, output=None))
            out = buf.getvalue()

            # The tool's own color codes are CSI sequences; an OSC payload is the
            # injection we are guarding against.
            self.assertNotIn("\x1b]", out)
            self.assertNotIn("pwned", out)
            self.assertIn("Invoice attached", out)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()