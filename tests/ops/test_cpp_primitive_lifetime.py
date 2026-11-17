"""The native primitive index must not outlive the graphs that own its entries."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize("name", ["exact_qgemv", "decode_attention"])
def test_native_primitive_cache_uses_weak_ownership(tmp_path, name):
    prefix = os.environ.get("MLX_PREFIX")
    c_prefix = os.environ.get("MLXC_PREFIX")
    if not prefix or not c_prefix:
        pytest.skip("native lifetime check requires the build's MLX_PREFIX and MLXC_PREFIX")
    native = Path(__file__).resolve().parents[2] / "rust" / "src" / f"{name}.cpp"
    if name == "exact_qgemv":
        check = """
          auto make = [&] {
            return primitive(256, 16, 4, 128, mx::float32, mx::float32, stream);
          };
          auto first = make();
          std::weak_ptr<ExactQGemv> observed = first;
          auto second = make();
          if (first != second) return 1;
          first.reset();
          if (observed.expired()) return 2;
          second.reset();
          if (!observed.expired()) return 3;
          return make() ? 0 : 4;
        """
    else:
        check = """
          auto make = [&] {
            return primitives(1, 1, 32, std::bit_cast<uint32_t>(1.0f), mx::float32, stream);
          };
          auto first = make();
          std::weak_ptr<Wrapped> partials = first.first, merge = first.second;
          auto second = make();
          if (first != second) return 1;
          first = {};
          if (partials.expired() || merge.expired()) return 2;
          second = {};
          if (!partials.expired() || !merge.expired()) return 3;
          auto fresh = make();
          return fresh.first && fresh.second ? 0 : 4;
        """
    source = tmp_path / "lifetime.cpp"
    source.write_text(
        f'#include "{native}"\n'
        "int main() {\n"
        "  auto stream = mx::default_stream(mx::Device::gpu);\n"
        f"{check}\n"
        "}\n"
    )
    executable = tmp_path / "lifetime"
    subprocess.run(
        [
            "c++", "-std=c++20", str(source),
            "-I", str(Path(prefix) / "include"),
            "-I", str(Path(c_prefix) / "include"),
            "-L", str(Path(prefix) / "lib"), "-lmlx",
            f"-Wl,-rpath,{Path(prefix) / 'lib'}", "-o", str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)
