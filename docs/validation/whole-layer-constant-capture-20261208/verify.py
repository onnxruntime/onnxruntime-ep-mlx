"""Verify archived functional capture evidence; no GPU required."""
from pathlib import Path
import gzip
import hashlib
import json

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
for name, expected in manifest["sha256"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name

def read(name):
    return gzip.decompress((root / name).read_bytes()).decode()

assert "318 passed; 0 failed" in read("tests.log.gz")
for kind in ["baseline", "final"]:
    for arm in ["fixed", "mutable"]:
        assert "1 passed; 0 failed" in read(f"{kind}-{arm}.log.gz")
        trace = json.loads(read(f"{kind}-{arm}.trace.json.gz"))
        claims = [e["args"] for e in trace if e["name"] == "mlx.getcapability"]
        assert len(claims) == 1 and claims[0]["claimed"] == 30
        assert claims[0]["unclaimed"] == 0 and claims[0]["fused_subgraphs"] == 1
        events = [e["args"] for e in trace if e["name"] == "mlx.region[general]"]
        count = 1 if kind == "final" else 4
        assert len(events) == count * 3
        assert len({e["region_id"] for e in events}) == count
        for rid in range(count):
            region = [e for e in events if e["region_id"] == rid]
            assert [e["cache"] for e in region] == ["MISS", "HIT", "HIT"]
            assert all(e["decline"] == "" for e in region)
            if kind == "final":
                assert all(e["nodes"] == 30 and e["packed_nodes"] == 2 for e in region)
print("verified: hashes, 318 tests, four Session cases and capture topology")
