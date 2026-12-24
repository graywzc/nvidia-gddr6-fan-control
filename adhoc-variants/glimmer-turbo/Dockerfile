# glimmer-turbo: a patched llama.cpp for Muse Glimmer 1.5 30B on one 24 GB card.
# https://github.com/NevermindNilas/glimmer-turbo
#
# Build ON the machine that will run it: llama.cpp compiles for the build
# host's CPU (GGML_NATIVE), so an image from another CPU can crash on start.
#   docker build -t glimmer-turbo:bbd3cb7 adhoc-variants/glimmer-turbo
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04 AS build
RUN apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends git cmake curl ca-certificates build-essential libssl-dev \
 && rm -rf /var/lib/apt/lists/*
ARG TURBO_REPO=https://github.com/NevermindNilas/glimmer-turbo
ARG TURBO_COMMIT=bbd3cb71ed5842cb94242ef56797172435349c9f
# "compute_cap, memory MiB" of the target card. No GPU is visible during
# `docker build`, and install.sh asks nvidia-smi for these two numbers.
ARG GPU_INFO="8.6, 24564"
ARG JOBS=12
RUN printf '#!/bin/sh\necho "%s"\n' "$GPU_INFO" > /usr/local/bin/nvidia-smi \
 && chmod +x /usr/local/bin/nvidia-smi
# The driver's libcuda is only mounted into running GPU containers; link against
# the toolkit's stub. It stays in this stage.
RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so.1
WORKDIR /src
# The project's own installer pins the llama.cpp commit and applies its patches.
RUN git init -q . \
 && git fetch -q --depth 1 "$TURBO_REPO" "$TURBO_COMMIT" \
 && git checkout -q FETCH_HEAD \
 && JOBS="$JOBS" ./install.sh --build-only
RUN mkdir -p /out/app /out/cuda \
 && cp -a llama.cpp/build/bin/llama-server llama.cpp/build/bin/*.so* /out/app/ \
 && cp -a /usr/local/cuda/lib64/libcudart.so.* /usr/local/cuda/lib64/libcublas.so.* \
          /usr/local/cuda/lib64/libcublasLt.so.* /out/cuda/ \
 && cp LICENSE /out/app/LICENSE.glimmer-turbo && cp LICENSE.llama.cpp /out/app/

FROM ubuntu:24.04
RUN apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends libssl3t64 libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/cuda /opt/cuda
COPY --from=build /out/app /app
RUN printf '/app\n/opt/cuda\n' > /etc/ld.so.conf.d/glimmer-turbo.conf && ldconfig
COPY entrypoint.sh /app/entrypoint.sh
ENTRYPOINT ["/app/entrypoint.sh"]
