"""Read a whole folder in parallel processes. Kept out of __main__: Windows workers cannot load functions from there."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

_MODEL = None


def _start() -> None:
    global _MODEL
    from .model import Form20Model

    _MODEL = Form20Model(threads=1)


def _one(path: str) -> Dict[str, Any]:
    return _MODEL.extract(path)


def batch(folder: Path, out: Path, workers: int) -> int:
    from .export import key_values, to_csv, to_key_value_csv
    from .model import SUPPORTED_EXTS

    files = sorted(p for p in ([folder] if folder.is_file() else folder.rglob("*")) if p.suffix.lower() in SUPPORTED_EXTS)
    if not files:
        print(f"No PDF or image files in {folder}")
        return 1
    first: Dict[str, Path] = {}
    same = {p: first.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), p) for p in files}  # exact copies: read once
    todo = list(first.values())
    t0 = time.perf_counter()
    done: Dict[Path, Dict[str, Any]] = {}
    with ProcessPoolExecutor(min(workers, len(todo)), initializer=_start) as pool:
        for n, (path, res) in enumerate(zip(todo, pool.map(_one, map(str, todo))), 1):
            done[path] = res
            print(f"\r{n}/{len(todo)} files read", end="", flush=True)
    base = folder if folder.is_dir() else folder.parent
    results: List[Dict[str, Any]] = []
    for p in files:
        res = {**done[same[p]], "file_name": str(p.relative_to(base))}
        if same[p] != p:
            res["notes"] = [*(res.get("notes") or []), f"same file as {same[p].relative_to(base)}"]
        results.append(res)
    out.mkdir(parents=True, exist_ok=True)
    (out / "form20.csv").write_text(to_csv(results), encoding="utf-8")
    (out / "form20.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "key_values.csv").write_text(to_key_value_csv(results), encoding="utf-8")
    (out / "key_values.json").write_text(json.dumps(key_values(results), indent=1, ensure_ascii=False), encoding="utf-8")
    count = lambda q: sum(r["quality"] == q for r in results)
    print(f"\n{len(files)} files ({len(todo)} different) in {time.perf_counter() - t0:.1f} s: {count('complete')} complete, "
          f"{count('partial')} to check, {count('review_needed') + count('error')} need review\nSaved: {out / 'form20.csv'}")
    return 0
