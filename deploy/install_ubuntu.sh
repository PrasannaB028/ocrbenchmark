#!/usr/bin/env bash
# One-shot install on Ubuntu 22.04/24.04 x86_64 VPS (no Docker). Run from the cloned repo:
#   sudo bash deploy/install_ubuntu.sh
set -euo pipefail
APP=/opt/invoice-ocr

apt-get update
apt-get install -y software-properties-common curl nginx openssl libgl1 libglib2.0-0 libgomp1
if ! command -v python3.11 >/dev/null; then
  add-apt-repository -y ppa:deadsnakes/ppa
  apt-get update
fi
apt-get install -y python3.11 python3.11-venv

id ocr >/dev/null 2>&1 || useradd --system --home "$APP" --shell /usr/sbin/nologin ocr
mkdir -p "$APP/results"
cp -r pyproject.toml README.md requirements.txt src models deploy "$APP"/
cd "$APP"

python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip setuptools wheel
.venv/bin/pip install paddlepaddle==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -c "import paddle; assert not paddle.is_compiled_with_cuda(); print('paddle CPU OK', paddle.__version__)"
chown -R ocr:ocr "$APP"
chmod 700 "$APP/results"

cp deploy/invoice-ocr.service /etc/systemd/system/invoice-ocr.service
API_KEY=$(openssl rand -hex 24)
sed -i "s/OCR_API_KEY=change-me-to-a-long-random-string/OCR_API_KEY=${API_KEY}/" /etc/systemd/system/invoice-ocr.service
chmod 600 /etc/systemd/system/invoice-ocr.service
systemctl daemon-reload
systemctl enable --now invoice-ocr

cp deploy/nginx-invoice-ocr.conf /etc/nginx/sites-available/invoice-ocr
ln -sf /etc/nginx/sites-available/invoice-ocr /etc/nginx/sites-enabled/invoice-ocr
nginx -t && systemctl reload nginx

echo "Waiting for workers to warm up..."
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8000/health && break; sleep 2; done
echo
echo "Installed. Logs: journalctl -u invoice-ocr -f"
echo "API key (enter it in the web UI, or send as header X-API-Key): ${API_KEY}"
