#!/bin/bash
cd /Users/adibos/Workspace/ipl-2026-predictions
source venv/bin/activate
python predict.py >> logs/daily.log 2>&1
