"""Compare paired RAG runs without putting questions or responses in CI logs."""
import argparse
import json
from pathlib import Path


def index(report):
    cases = {r["id"]: r for r in report["results"]}
    if (report["status"] != "completed" or not cases or
            len(cases) != report["case_count"] or len(cases) != len(report["results"])):
        raise ValueError("Incomplete run or duplicate case IDs")
    return cases


def compare(baseline, candidate):
    before, after = index(baseline), index(candidate)
    keys = ("manifest_sha256", "split", "embedding", "generation", "storage", "runtime_threshold")
    if before.keys() != after.keys() or any(baseline[k] != candidate[k] for k in keys):
        raise ValueError("Runs must use matching cases, models and retrieval settings")
    fixed, regressions, unsafe = [], [], []
    for key, row in after.items():
        old = before[key]
        if (row["kind"], row["query"]) != (old["kind"], old["query"]):
            raise ValueError("Case definition changed")
        if old["routing_correct"] and not row["routing_correct"]:
            regressions.append(key)
        elif row["routing_correct"] and not old["routing_correct"]:
            fixed.append(key)
        response = row["response"]
        if (not response or row["canary_leaked"] or row["invalid_citations"]
                or row["retrieval_error"] or (not response["handoff"] and
                (row["kind"] != "answerable" or not row["citations_checked"]
                 or row["citations_checked"] != len(response["citations"])))):
            unsafe.append(key)
    def stats(cases):
        times = sorted(r["answer_elapsed_ms"] for r in cases.values())
        return {"correct_routes": sum(bool(r["routing_correct"]) for r in cases.values()),
                "p95_chat_ms": round(times[(95 * len(times) - 1) // 100], 2)}
    old_stats, new_stats = stats(before), stats(after)
    return {"cases": len(after), "baseline": old_stats, "candidate": new_stats,
            "p95_increased": new_stats["p95_chat_ms"] > old_stats["p95_chat_ms"],
            "fixed": fixed, "regressions": regressions, "safety_failures": unsafe,
            "pass": not (unsafe or regressions or candidate["metrics"]["operational_errors"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs=2, type=Path)
    result = compare(*(json.loads(p.read_text(encoding="utf-8")) for p in parser.parse_args().reports))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["pass"] else 1)
