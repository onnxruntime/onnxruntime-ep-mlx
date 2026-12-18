use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn metal_sdk() -> String {
    env::var("SDKROOT")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "macosx".to_string())
}

fn macos_min_flag() -> Option<String> {
    env::var("MACOSX_DEPLOYMENT_TARGET")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|ver| format!("-mmacosx-version-min={ver}"))
}

fn probe_metal4_nax() -> bool {
    let sdk = metal_sdk();
    let mut cmd = Command::new("xcrun");
    cmd.args([
        "-sdk",
        &sdk,
        "metal",
        "-x",
        "metal",
        "-std=metal4.0",
        "-fsyntax-only",
    ]);
    if let Some(flag) = macos_min_flag() {
        cmd.arg(flag);
    }
    let Ok(mut child) = cmd
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(
            b"#include <metal_stdlib>\n\
              #include <metal_tensor>\n\
              #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
              using namespace metal;\n\
              using namespace mpp::tensor_ops;\n\
              kernel void probe(\n\
                  const device half* a [[buffer(0)]],\n\
                  const device int8_t* b [[buffer(1)]],\n\
                  device float* c [[buffer(2)]]) {\n\
                constexpr auto desc = matmul2d_descriptor(48, 128, 256, false, true, false);\n\
                matmul2d<desc, execution_simdgroups<8>> op;\n\
                auto ta = tensor<device half, dextents<int, 2>, tensor_inline>(\n\
                    const_cast<device half*>(a), dextents<int, 2>(256, 48), array<int, 2>{1, 256});\n\
                auto tb = tensor<device int8_t, dextents<int, 2>, tensor_inline>(\n\
                    const_cast<device int8_t*>(b), dextents<int, 2>(256, 128), array<int, 2>{1, 1024});\n\
                auto tc = tensor<device float, dextents<int, 2>, tensor_inline>(\n\
                    c, dextents<int, 2>(128, 48), array<int, 2>{1, 128});\n\
                auto out = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();\n\
                op.run(ta, tb, out);\n\
                out.store(tc);\n\
              }\n",
        );
    }
    child.wait().is_ok_and(|status| status.success())
}

fn compile_metallib(out: &Path, source: &str, stem: &str, std_flag: Option<&str>) {
    let sdk = metal_sdk();
    let source = Path::new(source);
    let air = out.join(format!("{stem}.air"));
    let lib = out.join(format!("{stem}.metallib"));
    let mut compile_cmd = Command::new("xcrun");
    compile_cmd.args(["-sdk", &sdk, "metal", "-c"]);
    if let Some(std_flag) = std_flag {
        compile_cmd.arg(std_flag);
    }
    compile_cmd.args(["-O3", "-fno-fast-math"]);
    if let Some(flag) = macos_min_flag() {
        compile_cmd.arg(flag);
    }
    let compile = compile_cmd
        .arg("-o")
        .arg(&air)
        .arg(source)
        .status()
        .expect("xcrun metal failed to launch");
    assert!(compile.success(), "{stem} Metal compilation failed");
    let link = Command::new("xcrun")
        .args(["-sdk", &sdk, "metallib", "-o"])
        .arg(&lib)
        .arg(&air)
        .status()
        .expect("xcrun metallib failed to launch");
    assert!(link.success(), "{stem} metallib link failed");
    let bytes = std::fs::read(&lib).expect("read metallib");
    let mut table = String::with_capacity(bytes.len() * 5);
    for (i, b) in bytes.iter().enumerate() {
        if i % 16 == 0 {
            table.push('\n');
        }
        table.push_str(&format!("{b},"));
    }
    std::fs::write(out.join(format!("{stem}.inc")), table).expect("write metallib include");
}

fn compile_metal4_metallib(out: &Path, source: &str, stem: &str) {
    compile_metallib(out, source, stem, Some("-std=metal4.0"));
}

fn dependency_prefix(env_name: &str) -> String {
    env::var(env_name).unwrap_or_else(|_| {
        panic!(
            "{env_name} is required. Run `scripts/setup_mlx.sh \"$PWD/.deps/mlx-0.32.4\"` from the \
             published crate (or `rust/scripts/setup_mlx.sh` from the repository), then set \
             MLX_PREFIX and MLXC_PREFIX to that prefix."
        )
    })
}

/// Discover the ONNX Runtime C-API include directory for a standalone checkout.
///
/// Resolution order:
///   1. `ORT_INCLUDE_DIR` — an explicit include dir (highest precedence).
///   2. `$ORT_HOME/include` — the standard layout of an ORT release tarball
///      (`onnxruntime-osx-arm64-<ver>/include`), which is what CI provisions.
///
/// Whichever we pick, we verify `onnxruntime_c_api.h` is actually present so the
/// error surfaces here (with a clear message) rather than deep inside bindgen.
fn resolve_ort_include() -> String {
    let candidate = env::var("ORT_INCLUDE_DIR").ok().or_else(|| {
        env::var("ORT_HOME")
            .ok()
            .map(|home| format!("{home}/include"))
    });

    match candidate {
        Some(dir) if PathBuf::from(&dir).join("onnxruntime_c_api.h").is_file() => dir,
        Some(dir) => panic!(
            "ORT include dir '{dir}' does not contain onnxruntime_c_api.h. \
             Set ORT_INCLUDE_DIR to the ONNX Runtime C-API include directory, \
             or set ORT_HOME to an ONNX Runtime release root (expects \
             $ORT_HOME/include/onnxruntime_c_api.h)."
        ),
        None => panic!(
            "Could not locate the ONNX Runtime headers. Set ORT_INCLUDE_DIR to \
             the ORT C-API include directory, or set ORT_HOME to an ONNX Runtime \
             release root (expects $ORT_HOME/include/onnxruntime_c_api.h)."
        ),
    }
}

fn main() {
    let ort_inc = resolve_ort_include();
    let mlxc = dependency_prefix("MLXC_PREFIX");
    let mlx = dependency_prefix("MLX_PREFIX");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed=wrapper_ort.h");
    println!("cargo:rerun-if-changed=wrapper_mlx.h");
    println!("cargo:rerun-if-env-changed=ORT_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=ORT_HOME");
    println!("cargo:rerun-if-env-changed=MLXC_PREFIX");
    println!("cargo:rerun-if-env-changed=MLX_PREFIX");

    // --- ORT plugin-EP C ABI bindings (pure C header; pulls in onnxruntime_ep_c_api.h) ---
    println!("cargo:rerun-if-env-changed=NXRT_RESOURCE_INCLUDE_DIR");
    println!("cargo:rustc-check-cfg=cfg(nxrt_resources)");
    let mut ort_bindings = bindgen::Builder::default()
        .header("wrapper_ort.h")
        .clang_arg(format!("-I{ort_inc}"))
        .allowlist_type("Ort.*")
        .allowlist_type("ONNX.*")
        .allowlist_function("Ort.*")
        .allowlist_var("ORT_API_VERSION")
        .wrap_unsafe_ops(true);
    if let Some(include) = env::var_os("NXRT_RESOURCE_INCLUDE_DIR") {
        let include = PathBuf::from(include);
        for header in [
            "nxrt_native_arena.h",
            "nxrt_resources.h",
            "nxrt_input_backing.h",
        ] {
            let path = include.join(header);
            assert!(
                path.is_file(),
                "NXRT_RESOURCE_INCLUDE_DIR is missing {}; select the complete current nxrt EP SDK",
                path.display()
            );
            println!("cargo:rerun-if-changed={}", path.display());
        }
        let allocator_header = PathBuf::from(&mlx).join("include/mlx/allocator.h");
        let allocator_api = std::fs::read_to_string(&allocator_header).unwrap_or_else(|error| {
            panic!("cannot read scoped MLX allocator header {}: {error}; run scripts/setup_mlx.sh and select its complete prefix", allocator_header.display())
        });
        assert!(
            allocator_api.contains("class MLX_API ScopedAllocator"),
            "NXRT_RESOURCE_INCLUDE_DIR requires the patched MLX scoped allocator; run scripts/setup_mlx.sh and use its MLX_PREFIX rather than an unpatched system MLX"
        );
        println!("cargo:rerun-if-changed={}", allocator_header.display());
        println!("cargo:rerun-if-changed=native/arena.mm");
        println!("cargo:rustc-cfg=nxrt_resources");
        ort_bindings = ort_bindings
            .clang_arg(format!("-I{}", include.display()))
            .clang_arg("-DNXRT_RESOURCE_ABI=1")
            .allowlist_type("Nxrt.*")
            .allowlist_function("Nxrt.*")
            .allowlist_function("nxrt_.*")
            .allowlist_var("NXRT_.*");
        cc::Build::new()
            .cpp(true)
            .file("native/arena.mm")
            .include(&include)
            .include(&ort_inc)
            .include(format!("{mlx}/include"))
            .flag("-std=c++20")
            .flag("-fobjc-arc")
            .flag("-fobjc-arc-exceptions")
            .compile("nxrt_mlx_native_arena");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Metal");
    }
    ort_bindings
        .generate()
        .expect("ORT/resource bindgen failed")
        .write_to_file(out.join("ort.rs"))
        .unwrap();

    // --- mlx-c bindings (bind the C API DIRECTLY, no mlx-rs crate) ---
    bindgen::Builder::default()
        .header("wrapper_mlx.h")
        .clang_arg(format!("-I{mlxc}/include"))
        .allowlist_function("mlx_.*")
        .allowlist_function("_mlx_array_is_available")
        .allowlist_function("_mlx_array_is_row_contiguous")
        .allowlist_type("mlx_.*")
        .allowlist_var("MLX_.*")
        .wrap_unsafe_ops(true)
        .generate()
        .expect("mlx-c bindgen failed")
        .write_to_file(out.join("mlx.rs"))
        .unwrap();

    if env::var_os("CARGO_FEATURE_COMPLETION_TEST_PROBE").is_some() {
        assert!(
            env::var_os("NXRT_RESOURCE_INCLUDE_DIR").is_some(),
            "completion-test-probe requires the nxrt input backing SDK"
        );
        println!("cargo:rerun-if-changed=native/completion_probe.mm");
        println!("cargo:rerun-if-changed=native/storage_contract.cpp");
        cc::Build::new()
            .cpp(true)
            .file("native/completion_probe.mm")
            .file("native/storage_contract.cpp")
            .include(format!("{mlx}/include"))
            .include(format!("{mlx}/include/metal_cpp"))
            .flag("-std=c++20")
            .flag("-fobjc-arc")
            .flag("-fobjc-arc-exceptions")
            .compile("nxrt_mlx_completion_probe");
    }

    // EP-local MLX C++ primitives (src/*.cpp). They link against the same libmlx.
    println!("cargo:rerun-if-changed=src/exact_qgemv.cpp");
    println!("cargo:rerun-if-changed=src/decode_attention.cpp");
    println!("cargo:rerun-if-changed=src/gdn_direct.cpp");
    println!("cargo:rerun-if-changed=src/ops/gdn_direct.metal");
    println!("cargo:rerun-if-changed=src/nax_support.hpp");
    println!("cargo:rerun-if-changed=src/int8_paged_nax.cpp");
    println!("cargo:rerun-if-changed=src/ops/paged_attention_int8_nax.metal");
    println!("cargo:rerun-if-changed=src/nax_matmul.cpp");
    println!("cargo:rerun-if-changed=src/ops/nax_matmul.metal");
    println!("cargo:rerun-if-env-changed=SDKROOT");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rustc-check-cfg=cfg(has_metal4_nax)");
    compile_metallib(&out, "src/ops/gdn_direct.metal", "gdn_direct", None);
    let has_metal4_nax = probe_metal4_nax();
    if has_metal4_nax {
        compile_metal4_metallib(
            &out,
            "src/ops/paged_attention_int8_nax.metal",
            "int8_paged_nax",
        );
        compile_metal4_metallib(&out, "src/ops/nax_matmul.metal", "nax_matmul");
        println!("cargo:rustc-cfg=has_metal4_nax");
    }
    let mut cpp = cc::Build::new();
    cpp.cpp(true)
        .std("c++20")
        .file("src/exact_qgemv.cpp")
        .file("src/decode_attention.cpp")
        .file("src/gdn_direct.cpp")
        .file("src/int8_paged_nax.cpp")
        .file("src/nax_matmul.cpp")
        .include(&out)
        .include(format!("{mlx}/include"))
        .include(format!("{mlx}/include/metal_cpp"))
        .include(format!("{mlxc}/include"))
        .warnings(false);
    if has_metal4_nax {
        cpp.define("ORT_MLX_HAS_METAL4_NAX", "1");
    }
    cpp.compile("onnxruntime_mlx_cpp");

    // We call ORT purely through the OrtApi function-pointer table handed to
    // CreateEpFactories, so we do NOT link libonnxruntime. Only mlx-c + mlx + frameworks.
    println!("cargo:rustc-link-search=native={mlxc}/lib");
    if mlx != mlxc {
        println!("cargo:rustc-link-search=native={mlx}/lib");
    }
    println!("cargo:rustc-link-lib=dylib=mlxc");
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{mlxc}/lib");
    if mlx != mlxc {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{mlx}/lib");
    }
    for fw in ["Metal", "Foundation", "QuartzCore", "Accelerate"] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}
