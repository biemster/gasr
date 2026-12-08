# Stage 1: fetch latest release binary + matching release tools/, then export SODA models (no C compiler!)
FROM python:3.12-slim AS builder
ARG TARGETARCH
ARG GITHUB_REPO=biemster/gasr

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir numpy marisa-trie

WORKDIR /work

RUN set -eu; \
    test -n "${GITHUB_REPO}" || { echo "Pass --build-arg GITHUB_REPO=<owner>/<repo>" >&2; exit 1; }; \
    ARCH="${TARGETARCH:-$(uname -m)}"; \
    case "${ARCH}" in \
        amd64|x86_64)  GARCH="amd64" ;; \
        arm64|aarch64) GARCH="arm64" ;; \
        *) echo "Unsupported arch: ${ARCH}" >&2; exit 1 ;; \
    esac; \
    LATEST_URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${GITHUB_REPO}/releases/latest")"; \
    TAG="${LATEST_URL##*/}"; \
    test -n "${TAG}" && test "${TAG}" != "latest"; \
    BIN="gasr-${TAG}-linux-${GARCH}"; \
    curl -fsSL "https://github.com/${GITHUB_REPO}/releases/download/${TAG}/${BIN}" -o "/tmp/${BIN}"; \
    curl -fsSL "https://github.com/${GITHUB_REPO}/releases/download/${TAG}/${BIN}.sha256" -o "/tmp/${BIN}.sha256"; \
    (cd /tmp && sha256sum -c "${BIN}.sha256"); \
    mv "/tmp/${BIN}" /usr/local/bin/gasr; \
    chmod +x /usr/local/bin/gasr; \
    rm -f "/tmp/${BIN}.sha256"; \
    curl -fsSL "https://github.com/${GITHUB_REPO}/archive/refs/tags/${TAG}.tar.gz" -o /tmp/src.tar.gz; \
    tar -xzf /tmp/src.tar.gz --strip-components=1 -C /work --wildcards '*/tools/*'; \
    rm -f /tmp/src.tar.gz

RUN python3 /work/tools/export_conch.py /tmp/soda --output /tmp/conch_en_us.bin && \
    mkdir -p /models && \
    mv /tmp/conch_en_us.bin /models/conch_en_us.bin && \
    cp /tmp/soda/endtoendmodel/*.vocab.bin /models/ && \
    cp /tmp/soda/endtoendmodel/*.mean_stddev /models/ && \
    rm -rf /tmp/soda

# Stage 2: tiny runtime image (static binary + exported models only)
FROM alpine:3.20
COPY --from=builder /usr/local/bin/gasr /usr/local/bin/gasr
COPY --from=builder /models /models

ENTRYPOINT ["/usr/local/bin/gasr"]
CMD ["/models", "--stdin", "--vad", "--no-pass2-live", "--casc-chunk-t", "4", "--jsonl"]
