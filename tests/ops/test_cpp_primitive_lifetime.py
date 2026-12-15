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
          {
            auto graph_primitive = make();
            observed = graph_primitive;
            mx::array out({1, 16}, mx::float32, graph_primitive,
                          {mx::ones({1, 256}, mx::float32, stream),
                           mx::zeros({16, 32}, mx::uint32, stream),
                           mx::ones({16, 2}, mx::float32, stream),
                           mx::ones({16, 2}, mx::float32, stream)});
            graph_primitive.reset();
            if (observed.expired()) return 4;
            mx::eval(out);
            if (!mx::all(mx::equal(out, mx::array(256.0f))).item<bool>()) return 5;
          }
          return observed.expired() ? 0 : 6;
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
          for (bool retain_partials : {false, true}) {
            auto split = make();
            auto keep = retain_partials ? split.first : split.second;
            std::weak_ptr<Wrapped> observed = keep;
            split = {};
            auto replay = make();
            keep.reset();
            replay = {};
            if (!observed.expired()) return 4;
          }
          {
            auto graph_primitives = make();
            partials = graph_primitives.first;
            merge = graph_primitives.second;
            auto q = mx::ones({1, 1, 1, 32}, mx::float32, stream);
            auto past = mx::ones({1, 1, 2, 32}, mx::float32, stream);
            auto parts = mx::array::make_arrays(
                {{1, 1, 128, 32}, {1, 1, 128}, {1, 1, 128}},
                {mx::float32, mx::float32, mx::float32},
                graph_primitives.first, {q, past, past, q, q});
            mx::array out({1, 1, 1, 32}, mx::float32, graph_primitives.second,
                          {parts[0], parts[1], parts[2]});
            graph_primitives = {};
            parts.clear();
            if (partials.expired() || merge.expired()) return 5;
            mx::eval(out);
            if (!mx::all(mx::equal(out, mx::array(1.0f))).item<bool>()) return 6;
          }
          return partials.expired() && merge.expired() ? 0 : 7;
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
