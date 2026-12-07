# Stage 1: fetch prebuilt libtensorflowlite_c.so + compile conch
FROM debian:bookworm-slim AS builder
ARG TARGETARCH
ARG TFLITE_VERSION=v2.17.1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN set -eu; \
    ARCH="${TARGETARCH:-$(uname -m)}"; \
    case "${ARCH}" in \
        amd64|x86_64)  TFA="linux_amd64" ;; \
        arm64|aarch64) TFA="linux_arm64" ;; \
        *) echo "Unsupported arch: ${ARCH}" >&2; exit 1 ;; \
    esac; \
    TF_VER="${TFLITE_VERSION#v}"; \
    curl -fsSL "https://github.com/tphakala/tflite_c/releases/download/${TFLITE_VERSION}/tflite_c_${TFLITE_VERSION}_${TFA}.tar.gz" \
        -o /tmp/tflite.tar.gz; \
    mkdir -p /tmp/tflite; \
    tar --no-same-owner -xzf /tmp/tflite.tar.gz -C /tmp/tflite; \
    cp -a /tmp/tflite/libtensorflowlite_c.so* /usr/local/lib/; \
    if [ ! -e /usr/local/lib/libtensorflowlite_c.so ]; then \
        ln -sf "libtensorflowlite_c.so.${TF_VER}" /usr/local/lib/libtensorflowlite_c.so; \
    fi; \
    ldconfig; \
    rm -rf /tmp/tflite /tmp/tflite.tar.gz

WORKDIR /src
COPY Makefile ./
COPY src ./src
RUN make

# Stage 2: tiny runtime image (~85 MB + SODAModels/)
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/local/lib/libtensorflowlite_c.so* /usr/local/lib/
COPY --from=builder /src/conch /usr/local/bin/conch
RUN ldconfig

ENTRYPOINT ["/usr/local/bin/conch"]
