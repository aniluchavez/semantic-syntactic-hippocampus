"""git clean filter: drop notebook outputs/execution counts so no printed data is committed, and redact
recording-session task numbers (see redact_task_ids.py)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from redact_task_ids import redact
nb = json.loads(redact(sys.stdin.read()))
for c in nb.get("cells", []):
    if c.get("cell_type") == "code":
        c["outputs"] = []; c["execution_count"] = None
    c.get("metadata", {}).pop("execution", None)
json.dump(nb, sys.stdout, indent=1, ensure_ascii=False); sys.stdout.write("\n")
