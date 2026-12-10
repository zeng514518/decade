"""
用 S3 HTTP ListObjectsV2 API（curl 逐页，单请求/页）拉取 Challenge 2019
公开训练集的完整文件清单，输出 key+size 到 meta/manifest_{A,B}.txt。

为什么不用 boto3 list_objects / urllib 循环：沙箱下会 SIGTERM；curl 单页请求可用。
这里每个分页仍是独立 curl 子进程，规避长 Python 网络循环。
"""
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
META = Path(__file__).resolve().parents[1] / "data" / "challenge2019" / "meta"
META.mkdir(parents=True, exist_ok=True)
BASE = "https://physionet-open.s3.amazonaws.com/?list-type=2&max-keys=1000&prefix=challenge-2019/1.0.0/training/"


def fetch_xml(url: str, out: Path) -> None:
    subprocess.run(["curl", "-sL", "--max-time", "40", url, "-o", str(out)], check=True)


def list_set(sub: str) -> Path:
    prefix = "training_setA" if sub == "A" else "training_setB"
    url = BASE + prefix + "/"
    rows = []
    token = None
    page = 0
    while True:
        page += 1
        u = url + (f"&continuation-token={urllib.parse.quote(token, safe='')}" if token else "")
        xml_path = META / f"_page_{sub}_{page}.xml"
        fetch_xml(u, xml_path)
        root = ET.parse(xml_path).getroot()
        for c in root.iter(NS + "Contents"):
            key = c.find(NS + "Key").text
            size = c.find(NS + "Size").text
            if key.endswith(".psv"):
                rows.append((key, int(size)))
        tr = root.find(NS + "IsTruncated")
        if tr is not None and tr.text == "true":
            token = root.find(NS + "NextContinuationToken").text
            if page > 60:
                raise RuntimeError("分页超过 60，异常")
        else:
            break
        xml_path.unlink(missing_ok=True)

    out = META / f"manifest_{sub}.txt"
    out.write_text("\n".join(f"{k}\t{s}" for k, s in rows), encoding="utf-8")
    nums = [int(k.split("/")[-1][1:-4]) for k, _ in rows]
    print(f"[{prefix}] {len(rows)} psv, page={page}, id {min(nums)}..{max(nums)}, "
          f"total {sum(s for _, s in rows)/1024/1024:.2f} MB")
    print(f"  manifest -> {out}")
    return out


if __name__ == "__main__":
    list_set("A")
    list_set("B")
