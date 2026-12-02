"""Check every installed file in the active venv against its wheel RECORD sha256 (detects files corrupted by a
hard stop / spot preemption shortly after install). Exit 1 and list the packages if anything differs."""
import base64
import csv
import hashlib
import pathlib
import sys

sp = pathlib.Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
bad, n = {}, 0
for rec in sp.glob("*.dist-info/RECORD"):
    for row in csv.reader(open(rec)):
        if len(row) < 2 or "=" not in (row[1] or ""):
            continue
        p = (sp / row[0]).resolve()
        if not p.exists():
            continue
        algo, want = row[1].split("=", 1)
        n += 1
        if base64.urlsafe_b64encode(hashlib.new(algo, p.read_bytes()).digest()).rstrip(b"=").decode() != want:
            bad.setdefault(rec.parent.name.split("-")[0], []).append(row[0])
# these two ship files that differ from their own RECORD on clean installs (seen on three fresh installs)
KNOWN_MISMATCH = {"pynvvideocodec", "torch_c_dlpack_ext"}
known = {k: bad.pop(k) for k in list(bad) if k in KNOWN_MISMATCH}
if known:
    print(f"[verify_venv] ignoring known RECORD mismatches in {sorted(known)}")
print(f"[verify_venv] {n} files checked, {sum(map(len, bad.values()))} corrupted in {sorted(bad)}")
sys.exit(1 if bad else 0)
