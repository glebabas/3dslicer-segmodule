#!/usr/bin/env bash
set -euo pipefail

# Stop any temporary nohup instances first
pkill -f "/home/koleni/3dslicer-segmodule/server/sam2_server.py" 2>/dev/null || true
pkill -f "127.0.0.1:18002:127.0.0.1:8002" 2>/dev/null || true
sleep 1

sudo cp /home/koleni/3dslicer-segmodule/deploy/koleni-sam2.service /etc/systemd/system/koleni-sam2.service
sudo cp /home/koleni/3dslicer-segmodule/deploy/koleni-sam2-tunnel.service /etc/systemd/system/koleni-sam2-tunnel.service
sudo systemctl daemon-reload
sudo systemctl enable --now koleni-sam2.service koleni-sam2-tunnel.service
sudo systemctl status --no-pager koleni-sam2.service koleni-sam2-tunnel.service
