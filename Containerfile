# Builds libcudaprofiling.so for the target platform against glibc 2.28
# symbols, so it loads into any process on glibc 2.28 or newer (RHEL/UBI 8,
# Ubuntu 20.04, manylinux_2_28 wheels). The CUDA driver loads it into
# applications, so musl is not an option.
#
#   docker buildx build -f Containerfile --platform linux/amd64,linux/arm64 -t cudaprofiling .
#   docker buildx build -f Containerfile --target export --output type=local,dest=out .

# Cross-compiles with zig on the build machine's architecture: no emulation
FROM --platform=$BUILDPLATFORM rust:1.100-slim-bookworm AS builder
ARG TARGETARCH
ARG GLIBC=2.28
RUN apt-get update \
    && apt-get install -y --no-install-recommends binutils python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir --break-system-packages ziglang==0.17.1 cargo-zigbuild==0.24.1
RUN case "$TARGETARCH" in \
      amd64) echo x86_64-unknown-linux-gnu ;; \
      arm64) echo aarch64-unknown-linux-gnu ;; \
      *) echo "unsupported TARGETARCH $TARGETARCH" >&2; exit 1 ;; \
    esac > /target && rustup target add "$(cat /target)"
WORKDIR /src

# Dependencies first, so source changes reuse their layer
COPY Cargo.toml Cargo.lock ./
RUN mkdir src && touch src/lib.rs \
    && cargo zigbuild --locked --release --features otlp --target "$(cat /target).$GLIBC" \
    && rm -rf src
COPY src src
RUN touch src/lib.rs \
    && cargo zigbuild --locked --release --features otlp --target "$(cat /target).$GLIBC" \
    && cp "target/$(cat /target)/release/libcudaprofiling.so" /libcudaprofiling.so

# The library must not need a newer glibc, and must keep the probe note the
# profiler attaches to (strip would remove it)
RUN newest=$(readelf -V /libcudaprofiling.so | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1) \
    && echo "newest glibc symbol: $newest" \
    && [ "$(printf '%s\n' "GLIBC_$GLIBC" "$newest" | sort -V | tail -1)" = "GLIBC_$GLIBC" ] \
    && readelf -n /libcudaprofiling.so | grep -q 'Name: event'

# Only the library, for release tarballs and local builds
FROM scratch AS export
COPY --from=builder /libcudaprofiling.so /

# For Kubernetes: an init container copies the library into a shared volume,
# or the image is mounted as an image volume
FROM busybox:1.37 AS runtime
COPY --from=builder /libcudaprofiling.so /usr/lib/libcudaprofiling.so
COPY LICENSE /usr/share/doc/cudaprofiling/LICENSE
