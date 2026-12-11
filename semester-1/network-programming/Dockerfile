# The course image: compilers, libpcap, libnet, libsctp, libcurl and the
# iproute2 tools the tests use to build network namespaces and veth pairs.
# The tests need a privileged container (see compose.yaml).
FROM debian:trixie

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential pkg-config \
        libpcap-dev libnet1-dev libsctp-dev libcurl4-openssl-dev \
        iproute2 iputils-ping tcpdump netcat-openbsd procps kmod python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
