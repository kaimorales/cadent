use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=objc/macos_bridge.h");
    println!("cargo:rerun-if-changed=objc/ui.m");
    println!("cargo:rerun-if-changed=objc/dashboard.m");
    println!("cargo:rerun-if-changed=objc/speech.m");
    println!("cargo:rerun-if-changed=objc/clipboard.m");
    println!("cargo:rerun-if-changed=objc/coreml_asr.m");
    println!("cargo:rerun-if-changed=objc/hotkeys.m");
    println!("cargo:rerun-if-changed=csrc/llm_engine.h");
    println!("cargo:rerun-if-changed=csrc/llm_engine.cpp");

    // 1. Objective-C macOS bridge (AppKit pill + menu bar + SFSpeech + clipboard + CoreML ANE ASR)
    cc::Build::new()
        .file("objc/ui.m")
        .file("objc/dashboard.m")
        .file("objc/speech.m")
        .file("objc/clipboard.m")
        .file("objc/coreml_asr.m")
        .file("objc/hotkeys.m")
        .include("objc")
        .flag("-fobjc-arc")
        .flag("-O3")
        .flag("-mmacosx-version-min=14.0")
        .flag("-Wno-deprecated-declarations")
        .compile("cadent_objc");

    // 2. C++ llama.cpp Metal engine (KV-cache prefix pinning + n-gram prompt-lookup speculative decode)
    println!("cargo:rerun-if-env-changed=CADENT_LLAMA_PREFIX");
    println!("cargo:rerun-if-env-changed=HOMEBREW_PREFIX");
    let llama_prefix = env::var("CADENT_LLAMA_PREFIX")
        .or_else(|_| env::var("HOMEBREW_PREFIX"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/opt/homebrew"));
    let include_dir = llama_prefix.join("include");
    let lib_dir = llama_prefix.join("lib");

    cc::Build::new()
        .cpp(true)
        .file("csrc/llm_engine.cpp")
        .include("csrc")
        .include(&include_dir)
        .flag("-std=c++17")
        .flag("-O3")
        .flag("-mmacosx-version-min=14.0")
        .compile("cadent_llm");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=llama");
    println!("cargo:rustc-link-lib=dylib=ggml");

    // Link Clang's compiler-rt macOS archive (provides ___isPlatformVersionAtLeast for ort-sys CoreML)
    if let Ok(out) = Command::new("clang").arg("--print-resource-dir").output() {
        if out.status.success() {
            let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let darwin_lib = PathBuf::from(dir).join("lib").join("darwin");
            if darwin_lib.join("libclang_rt.osx.a").exists() {
                println!("cargo:rustc-link-search=native={}", darwin_lib.display());
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
    }

    // 3. macOS system frameworks (zero Swift!)
    for fw in [
        "Cocoa",
        "Carbon",
        "CoreGraphics",
        "CoreFoundation",
        "ApplicationServices",
        "AVFoundation",
        "Speech",
        "CoreML",
        "Accelerate",
        "QuartzCore",
    ] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}
