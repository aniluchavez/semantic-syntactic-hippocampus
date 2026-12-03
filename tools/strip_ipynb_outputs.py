"""git clean filter: drop notebook outputs/execution counts so no printed data is committed."""
import sys, json
nb = json.load(sys.stdin)
for c in nb.get("cells", []):
    if c.get("cell_type") == "code":
        c["outputs"] = []; c["execution_count"] = None
    c.get("metadata", {}).pop("execution", None)
json.dump(nb, sys.stdout, indent=1, ensure_ascii=False); sys.stdout.write("\n")
