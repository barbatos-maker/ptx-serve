use std::{env, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    let status = command
        .status()
        .unwrap_or_else(|e| panic!("{command:?}: {e}"));
    assert!(status.success(), "{command:?} failed with {status}");
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../kernels");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    for dir in ["src", "include"] {
        println!("cargo:rerun-if-changed={}", root.join(dir).display());
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let mut sources: Vec<_> = root
        .join("src")
        .read_dir()
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "cu"))
        .collect();
    sources.sort();
    let mut objects = Vec::new();
    for batch in sources.chunks(3) {
        std::thread::scope(|scope| {
            for src in batch {
                let obj = out.join(src.file_name().unwrap()).with_extension("o");
                objects.push(obj.clone());
                let mut cmd = Command::new(cuda.join("bin/nvcc"));
                cmd.env("TMPDIR", &out)
                    .args([
                        "-std=c++17",
                        // -arch=sm_120a also emits generic sm_120 under CUDA 13.3.
                        "-gencode=arch=compute_120a,code=sm_120a",
                        "-O3",
                        "-c",
                        "-Xcompiler=-fPIC",
                        "-Xptxas=-warn-spills",
                        "-I",
                    ])
                    .arg(root.join("include"))
                    .arg(src)
                    .arg("-o")
                    .arg(obj);
                scope.spawn(move || run(&mut cmd));
            }
        });
    }
    // Recreate the archive to remove obsolete translation units.
    let archive = out.join("libptx_kernels.a");
    if archive.exists() {
        std::fs::remove_file(&archive).unwrap();
    }
    run(Command::new("ar").arg("rcs").arg(archive).args(objects));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=ptx_kernels");
    for lib in ["cudart", "cublasLt", "cuda", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}
