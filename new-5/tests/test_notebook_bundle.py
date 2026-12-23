"""Verify generated pod notebook contains all files and unpacks cleanly standalone."""

from __future__ import annotations

import base64
import json
import re
import tempfile
import unittest
import zlib
from pathlib import Path

import nbformat as nbf

from scripts.build_pod_notebook import build_notebook


class TestPodNotebookBundle(unittest.TestCase):
    def test_notebook_standalone_bundle_unpacks_and_parses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nb_path = build_notebook(Path(tmp) / "trusttune_rl_a100_pod.ipynb")
            nb = nbf.read(str(nb_path), as_version=4)
            self.assertGreaterEqual(len(nb.cells), 7)

            cell1_src = nb.cells[1]["source"]
            self.assertIn("_BUNDLE_SHA", cell1_src)
            self.assertIn(".trusttune_bundle_sha", cell1_src)
            m = re.search(r"_TRUSTTUNE_BUNDLE_B64 = ('[^']+'|\"[^\"]+\")", cell1_src)
            self.assertIsNotNone(m, "Embedded bundle missing from Cell 1")
            b64_str = eval(m.group(1))
            files = json.loads(zlib.decompress(base64.b64decode(b64_str)).decode("utf-8"))

            self.assertIn("pyproject.toml", files)
            self.assertIn("trusttune_rl/cli.py", files)
            self.assertIn("trusttune_rl/engine/gpu_engine.py", files)
            self.assertIn("trusttune_rl/security/rti.py", files)
            self.assertIn("trusttune_rl/security/progress_advantage.py", files)
            self.assertIn("trusttune_rl/governance/verilora.py", files)
            self.assertIn("trusttune_rl/governance/ostrom.py", files)

            # Materialize into a simulated blank pod folder and verify AST syntax of every unpacked .py
            unpack_dir = Path(tmp) / "blank_pod"
            for rel, content in files.items():
                dst = unpack_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
                if rel.endswith(".py"):
                    compile(content, rel, "exec")

            # Verify every code cell compiles as valid Python (stripping IPython ! lines)
            for idx, cell in enumerate(nb.cells):
                if cell["cell_type"] == "code":
                    py_lines = [
                        ln for ln in cell["source"].splitlines() if not ln.lstrip().startswith("!")
                    ]
                    compile("\n".join(py_lines), f"cell_{idx}", "exec")


if __name__ == "__main__":
    unittest.main()
