#!/bin/sh
# Build sendit-agent for the machines jobs run on, and place the results in the package.
# Usage: scripts/build_agents.sh [target...]
# Linux builds are fully static and use zig as the C compiler, so they need no Linux machine.
set -eu
cd "$(dirname "$0")/../agent"
bin="../src/sendit/adapters/agent/bin"
mkdir -p "$bin"
host="$(rustc -vV | sed -n 's/^host: //p')"
[ $# -gt 0 ] || set -- "$host" x86_64-unknown-linux-musl aarch64-unknown-linux-musl
for target in "$@"; do
    rustup target add "$target" >/dev/null 2>&1
    case "$target" in
    *-linux-musl)
        arch="${target%%-*}"
        tools="target/zig-$arch"
        mkdir -p "$tools"
        # cc-rs passes its own --target, which zig does not accept, so drop it.
        cat >"$tools/cc" <<WRAP
#!/bin/sh
for word do
    shift
    case "\$word" in --target=*) ;; *) set -- "\$@" "\$word" ;; esac
done
exec zig cc -target $arch-linux-musl "\$@"
WRAP
        printf '#!/bin/sh\nexec zig ar "$@"\n' >"$tools/ar"
        chmod +x "$tools/cc" "$tools/ar"
        name="$(echo "$target" | tr - _)"
        env "CC_$name=$PWD/$tools/cc" "AR_$name=$PWD/$tools/ar" \
            RUSTFLAGS="-C linker=rust-lld -C target-feature=+crt-static" \
            cargo build --release --quiet --target "$target"
        ;;
    *) cargo build --release --quiet --target "$target" ;;
    esac
    # Never overwrite a running executable in place. macOS can retain the old
    # code signature for that inode and terminate even newly launched workers.
    tmp=$(mktemp -d "$bin/.build.XXXXXXXX")
    trap 'rm -f "$tmp/agent"; rmdir "$tmp"' EXIT
    cp "target/$target/release/sendit-agent" "$tmp/agent"
    mv -f "$tmp/agent" "$bin/sendit-agent-$target"
    rmdir "$tmp"
    trap - EXIT
    echo "built $bin/sendit-agent-$target"
done
