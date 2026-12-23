#!/bin/bash
cd /mnt/d/YZS/lbm_multiphysics
echo "=== doc-links gate ==="
timeout 300 .venv/Scripts/python.exe scripts/check_doc_links.py 2>&1 | tail -20
echo "exit=$?"
