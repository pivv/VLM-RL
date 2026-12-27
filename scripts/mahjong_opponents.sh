#!/usr/bin/env bash
# Optional offline arena dependencies for Linux x86_64. Keep third-party
# weights, sources, JNI and Python extensions outside the repository index.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-all}" in all|mahjax|mortal|epsilon|miai|miai-h) target=${1:-all} ;; *) echo "Expected all, mahjax, mortal, epsilon, miai or miai-h" >&2; exit 2 ;; esac
py=""
for candidate in "${PYTHON_BIN:-}" .venv/bin/python .venv-cuda/bin/python .venv-wu-eval/bin/python python3 python; do
    [[ -n "$candidate" ]] || continue
    if py=$("$candidate" -c 'import sys; assert sys.version_info >= (3,11); print(sys.executable)' 2>/dev/null); then
        break
    fi
done
if [[ -z "$py" ]]; then echo 'Set PYTHON_BIN to a working Python 3.11+ interpreter.' >&2; exit 1; fi
echo "Arena Python $py"
dir="$PWD/runs/refs/players"
mkdir -p "$dir"
offline=${WU_ARENA_OFFLINE:-0}
if [[ -z "${WU_ARENA_OFFLINE:-}" && -f "$dir/.wu-ready" && "$target" =~ ^(epsilon|mahjax|miai)$ ]]; then
    offline=1
fi
require_online() {
    if [[ "$offline" == 1 ]]; then
        echo "Missing or invalid $1. Run bash scripts/mahjong_wu.sh prepare-arena on the online CPU node." >&2
        exit 1
    fi
}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

fetch() {
    local url=$1 file=$2 hash=$3 source
    shift 3
    if [[ -f "$file" ]] && echo "$hash  $file" | sha256sum -c --status; then return; fi
    require_online "$file"
    for source in "$url" "$@"; do
        echo "Download $source"
        if curl -fsSL --retry 2 --connect-timeout 15 "$source" -o "$file.part" && echo "$hash  $file.part" | sha256sum -c -; then
            mv "$file.part" "$file"
            return
        fi
    done
    echo "Download or SHA-256 check failed for $file" >&2
    return 1
}

if [[ $target == miai || $target == miai-h || $target == all ]]; then
    # Miai Mahjong by nanomena. Weights have a separate license from Mikiri.
    root="$dir/mikiri-2613"
    mkdir -p "$root"
    base=https://github.com/nanomena/mikiri/releases/download/v2613
    fetch "$base/MODEL-LICENSE.txt" "$root/MODEL-LICENSE.txt" b11e4bdff0567412fb02aa0825bf3b4ffed9e3bde3f2703544c394a20b8e2f3b
    fetch "$base/Mikiri-2613-linux-x64.tar.gz" "$root/Mikiri-2613-linux-x64.tar.gz" bbd58d94ea675232cae944ce02168373617f325cd076e45f50e37cdbdc224d81
    fetch "$base/riichi-4p-2613.safetensors" "$root/riichi-4p-2613.safetensors" 18fcb4e40aab77cb4d652614c27719f87ad446c97b5a6a218fa3cb1c30ef6a69
    if [[ $target == miai-h || $target == all || $offline != 1 ]]; then
        fetch "$base/riichi-4p-H-2613.safetensors" "$root/riichi-4p-H-2613.safetensors" cc3edb79e24d804e14a33300029aba920b00d701b7e6d000c56cbc04f65d90d1
    fi
    echo "Miai A/B/C weights checked"
    if [[ $target == miai-h || $target == all || $offline != 1 ]]; then
        echo "Miai H weights checked  $(wc -c < "$root/riichi-4p-H-2613.safetensors") bytes  $root/riichi-4p-H-2613.safetensors"
    fi
    fetch https://codeload.github.com/nanomena/mikiri/tar.gz/refs/tags/v2613 "$root/mikiri-source.tgz" 29e9ea6789db2b8b80991b2f61c1d04360c276ae384d56805c8016784ab6429a
    if [[ $offline == 1 ]]; then
        if [[ ! -f "$root/libmikiri_c.so" || ! -d "$root/bindings/python/mikiri" ]]; then
            require_online "Miai runtime"
        fi
    else
        tar -xzf "$root/Mikiri-2613-linux-x64.tar.gz" -C "$tmp" --strip-components=1
        tar -xzf "$root/mikiri-source.tgz" -C "$tmp" --strip-components=1 mikiri-2613/bindings/python
        mkdir -p "$root/bindings"
        cp -r "$tmp/bindings/python" "$root/bindings/"
        cp "$tmp"/{LICENSE,README.md,mikiri.json} "$root/"
        mv "$tmp/libmikiri_c.so" "$root/"
    fi
fi

if [[ $target == mahjax || $target == all ]]; then
    cache="$PWD/runs/mahjax-weights"
    mkdir -p "$cache"
    fetch https://huggingface.co/nissymorimori/mahjax-baselines/resolve/f633cf152e5e1ef46620153973006f9e435f5765/red_4p_ppo_v0.msgpack \
        "$cache/red_4p_ppo_v0.msgpack" f6b032d86c7120c735aaaa0c465fbdc8b23ab1a506d2f37d1946af9e60cdc47b
    if [[ ! -d "$dir/mahjax-deps/mahjax" ]]; then
        require_online "MahJax Python dependencies"
        "$py" -m pip install --target "$dir/mahjax-deps" mahjax==0.4.1 flax==0.10.7 jax==0.6.2
    fi
fi

if [[ $target == mortal || $target == all ]]; then
    base=https://huggingface.co/haor/Mortal-S42/resolve/524981f21a929e3c3b269f65af79b84163bd02ca
    root="$dir/Mortal-S42"
    mkdir -p "$root"
    fetch "$base/SHA256SUMS.txt" "$root/SHA256SUMS.txt" b0eafb5ca0a09c33b3fb40202c6a4842b2768fe5cdb0afff82716e7d345019c3
    while read -r hash path; do
        mkdir -p "$root/$(dirname "$path")"
        fetch "$base/$path" "$root/$path" "$hash"
    done < "$root/SHA256SUMS.txt"
    (cd "$root" && sha256sum --quiet -c SHA256SUMS.txt)
    bridge="$root/runtime/mortal/libriichi$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
    if [[ ! -f "$bridge" && ! -f "$root/runtime/mortal/libriichi.so" ]]; then
        require_online "Mortal runtime"
        if ! command -v cargo >/dev/null && [[ -x "$HOME/.cargo/bin/cargo" ]]; then
            export PATH="$HOME/.cargo/bin:$PATH"
        fi
        if ! cargo --version >/dev/null 2>&1 || ! rustc --version 2>/dev/null | awk -F '[ .]' 'NR==1 && $2==1 && $3>=90 { ok=1 } END {exit !ok}'; then
            # Install only the compiler, standard library and Cargo in a
            # disposable prefix. No rustup, shell profile or sudo required.
            [[ $(uname -sm) == "Linux x86_64" ]] || { echo "Mortal requires Rust 1.90+ on this platform." >&2; exit 1; }
            echo "Mortal-S42 weights verified. Preparing temporary Rust 1.90.0 for libriichi."
            toolchain="$dir/rust-1.90.0"
            mkdir -p "$toolchain"
            # SHA-256 from the upstream channel-rust-1.90.0 manifest.
            for component in rustc rust-std cargo; do
                case $component in
                    rustc) sha=48c2a42de9e92fcae8c24568f5fe40d5734696a6f80e83cc6d46eef1a78f13c9 ;;
                    rust-std) sha=663f4ab7945b392d5e5294dec1b050a66820a20e86f084ec37eeb0f2f7ff5569 ;;
                    cargo) sha=9853db03d68578a30972e2755c89c66aec035fec641cf8f3a7117c81eec2578d ;;
                esac
                pkg="$component-1.90.0-x86_64-unknown-linux-gnu"
                path="dist/2025-09-18/$pkg.tar.xz"
                fetch "https://static.rust-lang.org/$path" "$toolchain/$pkg.tar.xz" "$sha" \
                    "https://static-rust-lang-org.s3.amazonaws.com/$path"
                tar -xJf "$toolchain/$pkg.tar.xz" -C "$tmp"
                bash "$tmp/$pkg/install.sh" --prefix="$tmp/rust" --disable-ldconfig
            done
            export PATH="$tmp/rust/bin:$PATH" CARGO_HOME="$toolchain/cargo-home"
        fi
        # The release omits this workspace member. Only the Python encoder is needed.
        cp -a "$root/runtime" "$tmp/runtime"
        sed -i '/"exe-wrapper",/d' "$tmp/runtime/Cargo.toml"
        (cd "$tmp/runtime" && PYO3_PYTHON="$py" CARGO_BUILD_JOBS=2 CARGO_PROFILE_RELEASE_LTO=false \
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_PROFILE_RELEASE_DEBUG=0 cargo build --release -p libriichi --lib)
        cp "$tmp/runtime/target/release/libriichi.so" "$bridge.part"
        mv "$bridge.part" "$bridge"
    fi
    echo "Mortal-S42 weights and libriichi ready  $root"
fi

if [[ $target == epsilon || $target == all ]]; then
    base=https://github.com/KoutaChan/Epsilon/releases/download/epsilon-prism-v760
    jar=epsilon-prism-1.0-SNAPSHOT-all.jar
    fetch "$base/$jar" "$dir/$jar" d2e67af6946631890db3b088feb48cc5bf85f0ca8d29c1f680cdb6986893a34b
    fetch "$base/epsilon-prism-v760.zip" "$dir/epsilon-prism-v760.zip" d1c269fbbd4153ec4840fe3950cbd62fd14874bbdd263ebd377c7ae38cc48239
    if [[ ! -f "$dir/epsilon-prism-v760/m0/weights.bin" ]]; then
        require_online "Epsilon weights"
        "$py" -m zipfile -e "$dir/epsilon-prism-v760.zip" "$dir"
    fi
    echo "0b8a5af40a0b0bc3e546f6303293023d82f8258df0b4cf11670e2edfd54f2310  $dir/epsilon-prism-v760/m0/weights.bin" | sha256sum -c -
    if [[ ! -x "$dir/jdk/bin/javac" ]] && ! { [[ -n "${JAVA_HOME:-}" ]] && "$JAVA_HOME/bin/javac" -version 2>&1 | grep -q '^javac 21[. ]'; }; then
        fetch 'https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/OpenJDK21U-jdk_x64_linux_hotspot_21.0.13.1_2.tar.gz' \
            "$tmp/jdk.tar.gz" bb8a93f9ae6e7a693b2b721e85dbeff26ae1a77447985a8d7afcdd9c7cf6222e
        mkdir -p "$tmp/jdk"
        tar -xzf "$tmp/jdk.tar.gz" -C "$tmp/jdk" --strip-components=1
        mkdir -p "$dir/jdk"
        cp -a "$tmp/jdk/." "$dir/jdk/"
    fi
    if [[ ! -f "$dir/prism-cpu/libdjl_torch.so" ]]; then
        require_online "Epsilon JNI"
        if [[ -x "$dir/jdk/bin/javac" ]]; then export JAVA_HOME="$dir/jdk"; fi
        export PATH="$JAVA_HOME/bin:$PATH"
        if ! command -v ninja >/dev/null || ! command -v cmake >/dev/null || cmake --version | grep -q '^cmake version 4'; then
            "$py" -m pip install --target "$tmp/build-tools" 'cmake>=3.22,<4' ninja
            export PATH="$tmp/build-tools/bin:$PATH" PYTHONPATH="$tmp/build-tools${PYTHONPATH:+:$PYTHONPATH}"
        fi
        cxx=$(command -v clang++ || command -v "${CXX:-c++}") || { echo "Install a C++ compiler for Epsilon" >&2; exit 1; }
        "$py" -m pip install --target "$tmp/torch-cpu" --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
        # The published Java runtime uses the developer's fork of DJL.
        fetch https://codeload.github.com/KoutaChan/djl-rocm/tar.gz/44249bdaf5b4b223508abe49035fb1b92e9f3b4b \
            "$tmp/djl.tgz" 3ae9039d98f8a38b44a499ca21e7c4176d04f6657f4368ac9f2f88418f707bad
        tar -xzf "$tmp/djl.tgz" -C "$tmp" --strip-components=1
        (
            cd "$tmp/engines/pytorch/pytorch-native"
            javac -d build/classes -h build/include ../pytorch-engine/src/main/java/ai/djl/pytorch/jni/PyTorchLibrary.java
            cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
                -DCMAKE_PREFIX_PATH="$tmp/torch-cpu/torch"
            cmake --build build -j"${WU_BUILD_JOBS:-2}"
            mkdir -p "$dir/prism-cpu"
            cp -a "$tmp/torch-cpu/torch/lib/." "$dir/prism-cpu/"
            cp build/libdjl_torch.so "$dir/prism-cpu/"
        )
    fi
fi
