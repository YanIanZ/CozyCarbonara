ARG BUILD_BASE=debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c
ARG RUNTIME_BASE=debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c

FROM golang:1.26-bookworm@sha256:d82c8c8dab5c865232fec0667bc1d1e7796800739ec1cac0c9ba88dd744adeb0 AS edge-build
WORKDIR /src
COPY deployment/gateway/ ./
RUN CGO_ENABLED=0 go test ./... && CGO_ENABLED=0 go build -trimpath -o /gateway .

FROM scratch AS edge
COPY --from=edge-build /gateway /gateway
USER 10002:10002
ENTRYPOINT ["/gateway"]

FROM rust:1-bookworm@sha256:ee8a3230f0354f37138a93947f3e75893448215e160623e125340aa2da114b1d AS rust-build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY xtask/ xtask/
COPY src/ src/
RUN cargo build --jobs 2 --release --locked --bin cozy

FROM ${BUILD_BASE} AS native-build
ARG CUDA=OFF
ARG LLAMA_REV=7b923e60af99239b876f33c192b736623ab573cf
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git build-essential cmake ca-certificates
WORKDIR /src
RUN git init && git fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_REV" && \
    git checkout --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "$LLAMA_REV" && \
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA="$CUDA" \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DBUILD_SHARED_LIBS=OFF && cmake --build build --target llama-server -j2

FROM ${RUNTIME_BASE} AS runtime
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 libstdc++6 curl && rm -rf /var/lib/apt/lists/* && \
    mkdir -p /cache/cozycarbonara/models && chown -R 10001:10001 /cache
COPY --from=rust-build /src/target/release/cozy /usr/local/bin/cozy
COPY --from=native-build /src/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=native-build /src/LICENSE /usr/share/doc/llama.cpp/LICENSE
WORKDIR /app
COPY deployment/local.toml /app/cozy.toml
ENV XDG_CACHE_HOME=/cache COZY_LLAMA_SERVER=/usr/local/bin/llama-server
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/cozy"]
CMD ["serve","--host","127.0.0.1","--port","8080"]
