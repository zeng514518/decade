"""
下载 PhysioNet/CinC Challenge 2019 公开训练数据（A 集 + B 集）。

- 只下 training_setA / training_setB，不碰封存测试集。
- 文件清单来自 meta/manifest_{A,B}.txt（S3 ListObjectsV2 拉取，见 scripts/list_pages.sh）。
  **关键**：编号有跳号（A 集 id 到 20643 但只有 20336 个文件；B 集 100001..120000），
  绝不能假设连续，必须按 manifest 的真实 key 下载。
- 用 boto3 get_object（无需签名；list_objects 在沙箱被拦，故清单走 curl 脚本）。
- 断点续传：已存在且大小 > 0 的跳过；校验下载大小与 manifest 一致。
- 规模：A 20336 + B 20000 = 40336 例，约 243 MB（psv 原始大小）。
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "challenge2019" / "raw"
META = ROOT / "data" / "challenge2019" / "meta"
BUCKET = "physionet-open"
MAX_WORKERS = 10

_s3 = None


def client():
    global _s3
    if _s3 is None:
        _s3 = boto3.client(
            "s3",
            config=Config(signature_version=UNSIGNED, max_pool_connections=MAX_WORKERS + 2,
                          retries={"max_attempts": 3, "mode": "standard"}),
        )
    return _s3


def read_manifest(sub: str) -> list[tuple[str, int]]:
    p = META / f"manifest_{sub}.txt"
    if not p.exists():
        raise FileNotFoundError(f"清单不存在：{p}（先跑 bash scripts/list_pages.sh {sub}）")
    return [(line.split("\t")[0], int(line.split("\t")[1]))
            for line in p.read_text(encoding="utf-8").splitlines() if "\t" in line]


def fetch(sub: str, key: str, size: int) -> tuple[str, str, str]:
    fname = key.split("/")[-1]
    out = BASE / sub / fname
    if out.exists() and out.stat().st_size == size:
        return ("skip", fname, "")
    for attempt in range(3):
        try:
            body = client().get_object(Bucket=BUCKET, Key=key)["Body"].read()
            if len(body) != size or b"SepsisLabel" not in body[:300]:
                return ("bad", fname, f"size {len(body)}!={size}")
            out.write_bytes(body)
            return ("ok", fname, str(len(body)))
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return ("fail", fname, f"{type(e).__name__}: {e}")
            time.sleep(0.4 * (attempt + 1))
    return ("fail", fname, "unreachable")


def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    grand = time.time()
    for sub, label in [("training_setA", "A"), ("training_setB", "B")]:
        manifest = read_manifest(label)
        (BASE / sub).mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        stats = {"ok": 0, "skip": 0, "bad": 0, "fail": 0}
        fails = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(fetch, sub, key, size): key for key, size in manifest}
            for i, fut in enumerate(as_completed(futs), 1):
                status, fname, msg = fut.result()
                stats[status] += 1
                if status in ("fail", "bad"):
                    fails.append((fname, msg))
                if i % 5000 == 0:
                    print(f"[{sub}] {i}/{len(manifest)} ok={stats['ok']} skip={stats['skip']} "
                          f"fail={stats['fail']} bad={stats['bad']} {time.time()-t0:.0f}s", flush=True)
        print(f"[{sub}] DONE stats={stats} time={time.time()-t0:.0f}s", flush=True)
        if fails:
            print(f"[{sub}] first 10 failures: {fails[:10]}", flush=True)
    print(f"ALL DONE total={time.time()-grand:.0f}s", flush=True)


if __name__ == "__main__":
    main()
