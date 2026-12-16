# ggate-hooks: the Gödel Gate model gateway and Copilot Studio threat detection endpoint.
#
# Build from the root of a ggate-python checkout (a release tag, for example v0.7.1):
#
#   docker build -t ggate-hooks -f deploy/hooks/Dockerfile .
#   docker run --env-file hooks.env -p 8080:8080 ggate-hooks
#
# The image installs the SDK from this checkout, not from a package index.
FROM python:3.13-slim

COPY pyproject.toml README.md /tmp/ggate/
COPY src/ /tmp/ggate/src/
RUN pip install --no-cache-dir "/tmp/ggate[hooks]" && rm -rf /tmp/ggate

USER 10001
ENV GGATE_HOOKS_LISTEN=0.0.0.0:8080 \
    HOME=/tmp
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)"
ENTRYPOINT ["ggate-hooks"]
