# EDM Security Audit — v1.0.0

Performed: 2026-05-05
Auditor: Sean Patrick Morris / datasculptures

Each check below was run against the `src/edm/` tree before the v1.0.0 tag.

---

## 1. No pickle

**Check:** grep for `pickle` in `src/edm/`

**Result:** Two matches, both in `loaders.py`:
- Line 29–30: docstring explaining that pickle is intentionally not supported
- Line 101: `np.load(path, allow_pickle=False)` — correct
- Line 116: `np.load(path, allow_pickle=False)` — correct

**Finding:** PASS. All `numpy.load` calls explicitly set `allow_pickle=False`. The word "pickle" appears only in security-rationale documentation and as a parameter that disables it.

---

## 2. No subprocess

**Check:** grep for `subprocess`, `os.system`, `os.popen` in `src/edm/`

**Result:** Zero matches.

**Finding:** PASS.

---

## 3. No network

**Check:** grep for `urllib`, `requests`, `http`, `socket` in `src/edm/`

**Result:** Zero matches.

**Finding:** PASS. EDM is fully offline.

---

## 4. allow_pickle=False on all numpy.load calls

**Check:** grep for `np.load` and `numpy.load` in `src/edm/`

**Result:**
- `loaders.py:101` — `np.load(path, allow_pickle=False)`
- `loaders.py:116` — `np.load(path, allow_pickle=False)`
- `loaders.py:123` — appears in an error message string, not a call
- `loaders.py:145,153` — `np.loadtxt` (not `np.load`; loadtxt does not support pickle)

**Finding:** PASS. Both `np.load` call sites use `allow_pickle=False`.

---

## 5. No full resolved path exposure in error messages

**Check:** Manual review of all error messages in `src/edm/`

**Result:** All error messages use `path.name` (filename only), not `str(path)` or `path.resolve()`. Examples:
- `f"Labels file not found: {p.name}"` in `labels.py`
- `f"File {path.name} is {size / 1_000_000:.1f} MB..."` in `loaders.py`
- CLI errors use `Path(output_path).name` not the full resolved path

**Exception:** `config_path` option skips the path traversal guard — this is intentional and documented in CLAUDE.md with the rationale that operator-supplied config paths are trusted.

**Finding:** PASS.

---

## 6. File size checks before open()

**Check:** Manual review of `loaders.py` and `labels.py`

**Result:**
- `loaders.py`: `_check_file_size(p, max_bytes)` is called before `_load_npy`, `_load_npz`, or `_load_delimited`
- `labels.py:load_labels`: size check at line 58 before `open()` at line 64
- `labels.py:load_metadata`: size check at line 121 before dispatch at line 128

**Finding:** PASS. All file-reading paths check size before opening.

---

## 7. Explicit encoding on all text file opens

**Check:** grep for `open(` in `src/edm/`

**Result:**
- `config/thresholds.py:53` — `open(resolved, "rb")` — binary mode, encoding not applicable
- `labels.py:64` — `open(p, encoding="utf-8", errors="strict")`
- `labels.py:140` — `open(p, encoding="utf-8", errors="strict")`
- `labels.py:175` — `open(p, encoding="utf-8", errors="strict")`

Note: `loaders.py` uses `np.loadtxt` with `encoding="utf-8"` rather than `open()` directly.

**Finding:** PASS. All text-mode opens specify `encoding='utf-8', errors='strict'`.

---

## 8. No secrets or credentials

**Check:** grep for `api_key`, `password`, `secret`, `token` across `src/` and `tests/`

**Result:** Zero matches.

**Finding:** PASS.

---

## Summary

| Check | Result |
|-------|--------|
| No pickle | PASS |
| No subprocess | PASS |
| No network | PASS |
| allow_pickle=False | PASS |
| No full path in errors | PASS (config path exception documented) |
| File size checks before open | PASS |
| Explicit encoding on text opens | PASS |
| No secrets | PASS |

All checks pass. EDM v1.0.0 is safe to publish.
