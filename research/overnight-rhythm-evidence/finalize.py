"""Write final coverage and content hashes after all study outputs are stable."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "research/overnight-rhythm-evidence"
OUT = ROOT / "experiments/overnight_rhythm_evidence"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(name, obj):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    old = json.loads((OUT / "STATUS.json").read_text())
    counts = old["counts"]
    assert all(v["done"] == v["expected"] for v in counts.values())
    verify = json.loads((OUT / "verification.json").read_text())
    assert verify["status"] == "passed" and verify["source_hashes"]
    write("STATUS.json", {
        "start": "2026-12-23T05:32:22+09:00",
        "deadline": "2026-12-23T11:32:22+09:00",
        "completed": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "branch": "research/overnight-rhythm-evidence-20261223-053250",
        "base": "abbe4084f400520446f7d00b88fe19025b4567b5",
        "status": "complete",
        "jobs": [],
        "pending": [],
        "counts": counts,
        "additional_complete": ["local_dense_v2.jsonl: 59", "range_raw.jsonl: 118", "clean CPU rescore and source verification"],
        "limitations": ["Original C001 training schedule unavailable", "Natural donor matching has sparse coverage", "Development set repeatedly exposed", "No independent composition IDs"],
        "resource_estimate": old["resource_estimate"],
        "commands": [
            "CUDA_VISIBLE_DEVICES=0 sh research/overnight-rhythm-evidence/resume_gpu.sh",
            "sh research/overnight-rhythm-evidence/rescore.sh",
            "See research/overnight-rhythm-evidence/README.md for source verification"
        ]
    })
    files = sorted(p for p in CODE.rglob("*") if p.is_file() and p.suffix in (".py", ".sh", ".md") and "__pycache__" not in p.parts)
    write("study_sources.json", {str(p.relative_to(ROOT)): digest(p) for p in files})
    artifacts = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "artifact_manifest.json" and not p.name.endswith(".tmp"))
    write("artifact_manifest.json", {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in artifacts})
    print("Finalized", len(files), "sources and", len(artifacts), "artifacts")


if __name__ == "__main__":
    main()
