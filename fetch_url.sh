#!/usr/bin/env bash
# Chunked parallel downloader with per-chunk size checks and whole-file md5 verification.
# usage: fetch_url.sh <url> <outfile> <total_bytes> <md5|-> [chunks]
set -u
url=$1; out=$2; total=$3; md5=$4; n=${5:-8}
dir=$(dirname "$out"); base=$(basename "$out")
mkdir -p "$dir"; cd "$dir" || exit 1
out=$base
rm -f "$out" .part_"$base"_*
ch=$(( (total+n-1)/n ))
bounds() { i=$1; s=$((i*ch)); e=$((s+ch-1)); [ $e -ge $total ] && e=$((total-1)); echo "$s $e"; }

for round in 1 2 3 4 5 6; do
  bad=0
  for i in $(seq 0 $((n-1))); do
    read -r s e <<< "$(bounds $i)"
    want=$((e-s+1)); got=$(stat -c %s ".part_${base}_$i" 2>/dev/null || echo 0)
    [ "$got" != "$want" ] && bad=1
  done
  [ $bad -eq 0 ] && break
  echo "round $round: $base"
  for i in $(seq 0 $((n-1))); do
    read -r s e <<< "$(bounds $i)"
    want=$((e-s+1)); p=".part_${base}_$i"
    got=$(stat -c %s "$p" 2>/dev/null || echo 0)
    [ "$got" = "$want" ] && continue
    curl -sSL --fail --max-time 3600 -r "$s-$e" -o "$p" "$url" &
  done
  wait
done

for i in $(seq 0 $((n-1))); do cat ".part_${base}_$i"; done > "$out"
rm -f .part_"$base"_*
got=$(md5sum "$out" | cut -d' ' -f1)
echo "$base size=$(stat -c %s "$out")/$total md5=$got expected=$md5"
[ "$md5" = "-" ] || [ "$got" = "$md5" ]
