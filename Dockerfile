# Stage 1: build pure-C conch binary (~1s)
FROM alpine:3.20 AS builder
ARG TARGETARCH
RUN apk add --no-cache build-base

WORKDIR /src
COPY Makefile ./
COPY src ./src

# Enable AVX2+FMA on modern x86_64 Hassio hosts (set SIMD=0 for pre-2013 CPUs); ARM64 uses NEON automatically
RUN case "${TARGETARCH:-$(uname -m)}" in \
        amd64|x86_64) EXTRA="SIMD=1 CFLAGS='-O3 -std=c11 -Wall -Wextra -mavx2 -mfma -static'" ;; \
        *)            EXTRA="SIMD=1 CFLAGS='-O3 -std=c11 -Wall -Wextra -static'" ;; \
    esac; \
    eval make ENGINE=conch "$EXTRA" && strip conch

# Stage 2: ~10 MB Alpine runtime (ready for Home Assistant / Wyoming add-on)
FROM alpine:3.20
COPY --from=builder /src/conch /usr/local/bin/conch
ENTRYPOINT ["/usr/local/bin/conch"]
