#!/usr/bin/env bash
# 逐页 curl 拉 S3 ListObjectsV2，token 落盘，每页独立 curl 进程。
# 用法: bash scripts/list_pages.sh <A|B>
set -e
cd "$(dirname "$0")/.."
SUB="$1"
META="data/challenge2019/meta"
PFX="training_set${SUB}"
URL="https://physionet-open.s3.amazonaws.com/?list-type=2&max-keys=1000&prefix=challenge-2019/1.0.0/training/${PFX}/"
rm -f "$META/p_${SUB}"_*.xml "$META/manifest_${SUB}.txt"
# 第一页
curl -sL --max-time 40 "$URL" -o "$META/p_${SUB}_1.xml"
python - "$SUB" "$META" <<'PY'
import sys, urllib.parse, xml.etree.ElementTree as ET
sub, meta = sys.argv[1], sys.argv[2]
NS='{http://s3.amazonaws.com/doc/2006-03-01/}'
r=ET.parse(f'{meta}/p_{sub}_1.xml').getroot()
tr=r.find(NS+'IsTruncated')
tok=r.find(NS+'NextContinuationToken')
open(f'{meta}/token_{sub}.txt','w').write(urllib.parse.quote(tok.text,safe='') if tr is not None and tr.text=='true' else 'DONE')
PY
page=1
while true; do
  TOKEN=$(cat "$META/token_${SUB}.txt")
  [ "$TOKEN" = "DONE" ] && break
  page=$((page+1))
  if [ "$page" -gt 60 ]; then echo "too many pages"; exit 1; fi
  curl -sL --max-time 40 "${URL}&continuation-token=${TOKEN}" -o "$META/p_${SUB}_${page}.xml"
  python - "$SUB" "$META" "$page" <<'PY'
import sys, urllib.parse, xml.etree.ElementTree as ET
sub, meta, page = sys.argv[1], sys.argv[2], sys.argv[3]
NS='{http://s3.amazonaws.com/doc/2006-03-01/}'
r=ET.parse(f'{meta}/p_{sub}_{page}.xml').getroot()
tr=r.find(NS+'IsTruncated')
tok=r.find(NS+'NextContinuationToken')
open(f'{meta}/token_{sub}.txt','w').write(urllib.parse.quote(tok.text,safe='') if tr is not None and tr.text=='true' else 'DONE')
PY
  echo "page $page done"
done
# 汇总所有页
python - "$SUB" "$META" <<'PY'
import sys, xml.etree.ElementTree as ET
from pathlib import Path
sub, meta = sys.argv[1], sys.argv[2]
NS='{http://s3.amazonaws.com/doc/2006-03-01/}'
rows=[]
for x in sorted(Path(meta).glob(f'p_{sub}_*.xml')):
    r=ET.parse(x).getroot()
    for c in r.iter(NS+'Contents'):
        k=c.find(NS+'Key').text
        if k.endswith('.psv'):
            rows.append((k,int(c.find(NS+'Size').text)))
out=Path(meta)/f'manifest_{sub}.txt'
out.write_text('\n'.join(f'{k}\t{s}' for k,s in rows),encoding='utf-8')
nums=[int(k.split('/')[-1][1:-4]) for k,_ in rows]
print(f'[{sub}] {len(rows)} psv, id {min(nums)}..{max(nums)}, {sum(s for _,s in rows)/1024/1024:.2f} MB -> {out}')
PY
