import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from warmbatch.cli import main


class TestCli(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.input = self.dir / "in.jsonl"
        self.output = self.dir / "plan.jsonl"
        self.mapping = self.dir / "plan.jsonl.map.json"
        self.original = [
            b' { "custom_id": "secret-1", "body":{"prompt_token_ids":[1,2,3]}} ',
            b'{"custom_id":"secret-2","body":{"prompt_token_ids":[4,5,6]}}',
            b'{"custom_id":"secret-3","body":{"prompt_token_ids":[1,2,7]}}',
            b'{"custom_id":"secret-4","body":{"prompt_token_ids":[4,5,8]}}',
        ]
        self.input.write_bytes(b"\r\n".join(self.original))

    def invoke(self, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            got = main([str(a) for a in args])
        self.assertEqual(got, code, (args, out.getvalue(), err.getvalue()))
        return err.getvalue() if code == 2 else out.getvalue()

    def test_no_writes_by_default(self):
        stats = json.loads(self.invoke("plan", self.input, "--block-size", 2, "--json"))
        self.assertEqual(stats["order"], [0, 2, 1, 3])
        self.assertEqual(stats["saved"], 4)
        self.assertEqual(list(self.dir.iterdir()), [self.input])

    def test_explain_aligned_by_input(self):
        args = ("plan", self.input, "--block-size", 2, "--explain")
        rows = json.loads(self.invoke(*args, "--json"))["by_input"]
        self.assertEqual([r["evicted"] for r in rows["before"]], [0, 0, 2, 2])
        self.assertEqual([r["cached"] for r in rows["after"]], [0, 0, 2, 2])
        self.assertIn("Lost to capacity", self.invoke(*args))

    def test_raw_positional_and_verify(self):
        self.invoke("plan", self.input, "--block-size", 2, "-o", self.output)
        self.assertEqual(
            self.output.read_bytes().splitlines(), [self.original[i] for i in [0, 2, 1, 3]]
        )
        if os.name == "posix":
            self.assertEqual(self.output.stat().st_mode & 0o077, 0)
        restored = self.dir / "restored"
        self.invoke("restore", self.output, "--map", self.mapping, "-o", restored)
        self.assertEqual(restored.read_bytes().splitlines(), self.original)
        self.invoke("verify", self.input, restored)
        changes = json.loads(
            self.invoke("verify", self.input, self.output, "--field", "custom_id", "--json", code=1)
        )
        self.assertEqual(changes, {"rows": 4, "changed": 2, "lines": [2, 3]})
        self.invoke("verify", self.input, restored, "--field", "missing", code=2)

    def test_id_aware(self):
        self.invoke(
            "plan", self.input, "--block-size", 2, "-o", self.output, "--id-field", "custom_id"
        )
        self.assertNotIn("secret-", self.mapping.read_text())
        results = self.dir / "answers.jsonl"
        restored = self.dir / "restored"
        results.write_text(
            "".join(
                json.dumps({"answer": i, "custom_id": f"secret-{i}"}) + "\n" for i in [4, 1, 3, 2]
            )
        )
        self.invoke("restore", results, "--map", self.mapping, "-o", restored)
        self.assertEqual(
            [json.loads(v)["answer"] for v in restored.read_text().splitlines()], [1, 2, 3, 4]
        )
        results.write_text(results.read_text().replace("secret-2", "secret-5"))
        self.invoke("restore", results, "--map", self.mapping, "-o", self.dir / "bad", code=2)
        results.write_text(results.read_text().replace("secret-5", "secret-1"))
        self.invoke("restore", results, "--map", self.mapping, "-o", self.dir / "bad", code=2)

    def test_split_join(self):
        s = json.loads(
            self.invoke(
                "split",
                self.input,
                "--block-size",
                2,
                "--workers",
                2,
                "--overhead",
                4,
                "-o",
                self.output,
                "--json",
            )
        )
        self.assertEqual(s["rows"], [2, 2])
        self.assertEqual(s["prefill"], [4, 4])
        self.assertEqual(s["loads"], [12, 12])
        joined = self.dir / "joined"
        joined.write_bytes(
            b"".join(p.read_bytes() for p in sorted(self.dir.glob("plan.jsonl.*.jsonl")))
        )
        self.invoke("restore", joined, "--map", self.mapping, "-o", self.dir / "restored")
        self.assertEqual((self.dir / "restored").read_bytes().splitlines(), self.original)
        self.invoke("split", self.input, "--workers", 8, "-o", self.dir / "bad", code=2)

    def test_domains(self):
        for key in (
            "tenant",
            "tenant_id",
            "cache_salt",
            "model",
            "adapter",
            "lora_request",
            "lora",
        ):
            items = [json.loads(r) for r in self.original]
            for i, item in enumerate(items):
                item["body"][key] = i
            self.input.write_text("\n".join(map(json.dumps, items)))
            stats = json.loads(self.invoke("plan", self.input, "--block-size", 2, "--json"))
            self.assertEqual(stats["saved"], 0)
        self.input.write_bytes(b"\n".join(self.original))
        stats = json.loads(
            self.invoke("plan", self.input, "--block-size", 2, "--key-field", "custom_id", "--json")
        )
        self.assertEqual(stats["saved"], 0)

    def test_proxy_html_privacy(self):
        sentinel = "PRIVATE_01010</script><script>secret()"
        self.input.write_text(json.dumps({"prompt": sentinel, "tenant": "private-tenant"}) + "\n")
        self.invoke("plan", self.input, code=2)
        self.invoke("plan", self.input, "--bytes", "--cache-tokens", 1024, code=2)
        html = self.dir / "report.html"
        stats = json.loads(self.invoke("plan", self.input, "--bytes", "--html", html, "--json"))
        self.assertEqual(stats["unit"], "bytes")
        self.assertEqual(stats["total"], len(sentinel.encode()))
        text = html.read_text()
        for value in (
            "PRIVATE_01010",
            "private-tenant",
            str(self.input),
            "/*DATA*/",
            "/*APP*/",
            "/*CARD*/",
            "/*STYLE*/",
            "/*ENGINE*/",
        ):
            self.assertNotIn(value, text)
        self.assertIn("connect-src 'none'", text)
        self.assertIn("const DATA =", text)
        self.invoke("demo", "--html", html, code=2)
        self.assertEqual(text, html.read_text())

    def test_local_chat_template(self):
        self.input.write_text(json.dumps({"messages": [{"role": "user", "content": "hello"}]}))
        self.invoke("plan", self.input, "--bytes", code=2)
        tok = Mock()
        tok.apply_chat_template.return_value = "formatted"
        tok.encode.return_value = [1, 2, 3]
        with patch("warmbatch.files.import_module") as module:
            factory = module.return_value.AutoTokenizer.from_pretrained
            factory.return_value = tok
            self.invoke("plan", self.input, "--tokenizer", self.dir)
            factory.assert_called_once_with(
                str(self.dir.resolve()), local_files_only=True, trust_remote_code=False
            )
            tok.encode.assert_called_once_with("formatted", add_special_tokens=False)

    def test_no_clobber_or_partial_map(self):
        self.output.write_text("keep")
        self.invoke("plan", self.input, "-o", self.output, code=2)
        self.assertEqual(self.output.read_text(), "keep")
        self.assertFalse(self.mapping.exists())
        self.invoke("plan", self.input, "-o", self.input, code=2)
        self.assertEqual(self.input.read_bytes(), b"\r\n".join(self.original))

    def test_invalid_inputs(self):
        for sample in (
            b"",
            b"\n",
            b"[]",
            b"{",
            b'{"prompt":"x","prompt":"y"}',
            b'{"prompt_token_ids":[true]}',
            b'{"prompt_token_ids":[NaN]}',
            b'{"prompt_token_ids":[1],"prompt":"x"}',
            b"\xff",
            b'{"body":[]}',
            b'{"images":[],"prompt_token_ids":[1]}',
        ):
            self.input.write_bytes(sample)
            self.invoke("plan", self.input, "-o", self.output, code=2)
            self.assertFalse(self.output.exists())

    def test_invalid_map(self):
        for perm in ([1, 2, 0], [1, 1, 2, 3], [True, 0, 2, 3], [-1, 2, 3, 4], "no"):
            self.mapping.write_text(json.dumps({"format": "warmbatch/1", "order": perm}))
            self.invoke("restore", self.input, "--map", self.mapping, "-o", self.output, code=2)
        self.assertFalse(self.output.exists())
