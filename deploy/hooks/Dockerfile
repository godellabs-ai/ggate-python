# ggate-hooks: the Gödel Gate model gateway and Copilot Studio threat detection endpoint.
#
#   docker build -t ggate-hooks -f deploy/hooks/Dockerfile .
#   docker run --env-file hooks.env -p 8080:8080 ggate-hooks
#
# Installs ggate from a wheel in dist/ when there is one (a local build), else from PyPI.
FROM python:3.13-slim

COPY dis[t]/ /tmp/dist/
RUN set -eux; \
    wheel="$(ls /tmp/dist/ggate-*.whl 2>/dev/null | head -n 1 || true)"; \
    if [ -n "$wheel" ]; then pip install --no-cache-dir "${wheel}[hooks]"; else pip install --no-cache-dir "ggate[hooks]"; fi; \
    rm -rf /tmp/dist

USER 10001
ENV GGATE_HOOKS_LISTEN=0.0.0.0:8080 \
    HOME=/tmp
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)"
ENTRYPOINT ["ggate-hooks"]
