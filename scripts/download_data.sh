#!/usr/bin/env bash
# UCI Online Retail II (CC BY 4.0). ~45 MB zip containing online_retail_II.xlsx.
set -euo pipefail
cd "$(dirname "$0")/../data"
curl -fL -o online_retail_ii.zip "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
unzip -o online_retail_ii.zip
rm online_retail_ii.zip
ls -lh
