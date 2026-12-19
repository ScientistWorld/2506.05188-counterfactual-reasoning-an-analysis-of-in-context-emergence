"""Import guard for redteam tooling.

In the current job container, importing the vendored transformers (method/vendor)
fails with `No module named 'tokenizers.trainers'` (see redteam/env_probe.txt).
The ICCR model code never uses tokenizers, so mark the package unavailable before
transformers is imported: importlib.util.find_spec("tokenizers") then returns
None and transformers skips its fast-tokenizer imports.  Model code is unchanged.
"""

import importlib.util
import sys


def block_tokenizers():
    if "transformers" in sys.modules:
        return
    try:
        spec = importlib.util.find_spec("tokenizers")
        where = None if spec is None else (spec.origin, list(spec.submodule_search_locations or []))
    except Exception as exc:  # pragma: no cover
        where = f"find_spec error: {exc!r}"
    print(f"[no_tokenizers] tokenizers spec before blocking: {where}", flush=True)
    sys.modules["tokenizers"] = None


def import_models_module():
    """Import method/iccr/src/models.py; vendored transformers first, site-packages fallback."""
    import traceback

    block_tokenizers()
    try:
        import models  # noqa: F401
        print("[no_tokenizers] models imported with transformers from",
              sys.modules["transformers"].__file__, flush=True)
        return sys.modules["models"]
    except Exception:
        traceback.print_exc()
        print("[no_tokenizers] vendored import failed; retrying with site-packages transformers", flush=True)
    for name in [m for m in sys.modules if m == "transformers" or m.startswith("transformers.") or m == "models"]:
        del sys.modules[name]
    sys.path[:] = [p for p in sys.path if not p.rstrip("/").endswith("method/vendor")]
    import models  # noqa: F401,F811
    print("[no_tokenizers] models imported with transformers from",
          sys.modules["transformers"].__file__, flush=True)
    return sys.modules["models"]
