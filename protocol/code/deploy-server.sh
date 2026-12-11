#!/usr/bin/env bash
set -euo pipefail

# DermaDepth One-Click Production Docker Deployment & Automated NAR Verification Script
# Usage:
#   1) Bare IP / Port 8000 test:
#        bash deploy-server.sh
#   2) Public HTTPS domain (automatic Let's Encrypt TLS via Caddy on ports 80/443):
#        DERMADEPTH_DOMAIN=dermadepth.org bash deploy-server.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] Docker is not installed. Install Docker Engine first: curl -fsSL https://get.docker.com | sh"
  exit 1
fi

DOMAIN="${DERMADEPTH_DOMAIN:-}"

if [ -n "$DOMAIN" ]; then
  echo "[1/3] Launching DermaDepth + Caddy automatic HTTPS for domain: https://${DOMAIN}"
  DERMADEPTH_DOMAIN="$DOMAIN" docker compose -f docker-compose.prod.yml up -d --build
  CHECK_URL="http://127.0.0.1:8000"
  PUBLIC_URL="https://${DOMAIN}"
else
  echo "[1/3] Launching DermaDepth standalone Docker container on port 8000..."
  docker compose -f docker-compose.yml up -d --build
  CHECK_URL="http://127.0.0.1:8000"
  PUBLIC_URL="http://<YOUR_SERVER_IP>:8000"
fi

echo "[2/3] Waiting for container healthcheck..."
for i in $(seq 1 30); do
  if curl -fsS "${CHECK_URL}/api/v1/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "[3/3] Running NAR Web Server readiness smoke test (Health + Zero-Cookie + Demos 1-3)..."
curl -fsS "${CHECK_URL}/api/v1/health"
echo ""

HEADERS="$(curl -fsSI "${CHECK_URL}/")"
if echo "$HEADERS" | grep -qi "^set-cookie:"; then
  echo "[ERROR] Unexpected Set-Cookie header detected!"
  exit 1
fi
echo "[PASS] Homepage HTTP 200 & zero Set-Cookie confirmed."

for DEMO in demo1_acute_wound_visium demo2_keloid_xenium demo3_pmma_microsphere_xenium; do
  RESP="$(curl -fsS -X POST "${CHECK_URL}/api/v1/demo/${DEMO}")"
  echo "[PASS] ${DEMO} -> $(echo "$RESP" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(f"RFDI={d[\"rfdi_fibrosis_probability\"]}, N={d[\"n_cells_or_spots\"]}, elapsed={d[\"elapsed_sec\"]}s, mode={d[\"geometry_mode\"]}")')"
done

echo ""
echo "================================================================="
echo "DermaDepth is LIVE and PASSED all NAR Web Server smoke checks!"
echo "Local check URL : ${CHECK_URL}"
echo "Public URL      : ${PUBLIC_URL}"
if [ -n "$DOMAIN" ]; then
  echo "Verify externally with: curl -I https://${DOMAIN}/api/v1/health"
fi
echo "================================================================="
