# Toolchains for every NPR topic: C with pthreads, Sun RPC and ZeroMQ, C++ gRPC,
# Java, Python and Ada. Build with `make image` from this folder.
FROM debian:trixie

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential pkg-config \
        libtirpc-dev rpcsvc-proto rpcbind \
        libzmq3-dev \
        protobuf-compiler libprotobuf-dev protobuf-compiler-grpc libgrpc++-dev \
        openjdk-21-jdk-headless \
        gnat gprbuild \
        python3 python3-venv \
        procps netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /work
