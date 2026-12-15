"""Package/bootstrap contracts that run without Metal or network downloads."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "rust/patches/mlx-scoped-allocator.patch"


class ScopedDependencyCacheTests(unittest.TestCase):
    def _prefix(self, root, patch_hash):
        prefix = root / "install"
        headers = prefix / "include/mlx"
        (headers / "c").mkdir(parents=True)
        (prefix / "lib").mkdir()
        (headers / "version.h").write_text("#define MLX_VERSION_MAJOR 0\n#define MLX_VERSION_MINOR 32\n#define MLX_VERSION_PATCH 4\n")
        (headers / "allocator.h").write_text("class MLX_API ScopedAllocator {};\n")
        (headers / "c/ops.h").write_text("mlx_cumsum_axis(\n")
        (headers / "c/fast.h").write_text("force_fused\n")
        for name in ["libmlx.dylib", "libmlxc.dylib", "mlx.metallib"]:
            (prefix / "lib" / name).write_bytes(b"fixture-cache-artifact")
        (prefix / ".onnxruntime-mlx-deps").write_text(
            "MLX_VERSION=0.32.4\n"
            "MLX_COMMIT=36969c094354086e15d2a327a9c50feb20b9cf11\n"
            "MLXC_COMMIT=57731b00e8bed710e0750e7356da9f18f8eb3e20\n"
            f"SCOPED_PATCH_SHA256={patch_hash}\n"
        )
        return prefix

    def _run(self, root, prefix):
        # If either cache arm attempts a download, fail rather than touching network.
        tools = root / "tools"
        tools.mkdir()
        curl = tools / "curl"
        curl.write_text("#!/bin/sh\necho unexpected-network >&2\nexit 99\n")
        curl.chmod(0o755)
        env = {key: value for key, value in os.environ.items() if key not in {"MLX_VERSION", "MLX_COMMIT", "MLXC_COMMIT"}}
        env["PATH"] = str(tools) + os.pathsep + env["PATH"]
        return subprocess.run(["bash", str(ROOT / "rust/scripts/setup_mlx.sh"), str(prefix)], env=env, capture_output=True, text=True)

    def test_current_patch_cache_needs_no_network_or_rebuild(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = self._prefix(root, hashlib.sha256(PATCH.read_bytes()).hexdigest())
            result = self._run(root, prefix)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("unexpected-network", result.stderr)

    def test_other_patch_identity_is_refused_without_destroying_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = self._prefix(root, "0" * 64)
            artifact = prefix / "lib/libmlx.dylib"
            before = artifact.read_bytes()
            result = self._run(root, prefix)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Choose a new empty prefix", result.stderr)
            self.assertNotIn("unexpected-network", result.stderr)
            self.assertEqual(artifact.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
