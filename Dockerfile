# x86_64 is required: the v0.4.26 solc static binary only exists for linux-amd64.
FROM --platform=linux/amd64 python:3.8-bullseye

ENV PYTHONUNBUFFERED=1 \
    SOLCX_BINARY_PATH=/root/.solcx

COPY fuzzer/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Pre-install solc v0.4.26 where py-solc-x looks for it (~/.solcx/solc-v<version>).
# py-solc-x 1.1.1 still points at the retired solc-bin.ethereum.org, so fetch the
# GitHub release asset directly instead of using solcx.install_solc().
RUN mkdir -p /root/.solcx \
    && wget -q -O /root/.solcx/solc-v0.4.26 \
       https://github.com/ethereum/solidity/releases/download/v0.4.26/solc-static-linux \
    && chmod +x /root/.solcx/solc-v0.4.26

WORKDIR /app
COPY . /app

ENTRYPOINT ["python3", "fuzzer/main.py"]
