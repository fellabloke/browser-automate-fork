"""Summarize provider telemetry from a formatted Agent First Browse log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_first_browse.telemetry import RunTelemetry, parse_event_lines


def summarize(path: str | Path) -> dict:
    log_path = Path(path)
    events, candidates, malformed = parse_event_lines(
        log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    )
    telemetry = RunTelemetry(str((events[0] if events else {}).get("run_id", "")))
    for event in events:
        telemetry.record(event)
    for candidate in candidates:
        telemetry.record_candidate(candidate)
    summary = telemetry.summary()
    summary["parsed_events"] = len(events)
    summary["parsed_candidates"] = len(candidates)
    summary["malformed_event_lines"] = malformed
    return summary


def _human(summary: dict) -> str:
    counts = summary["counts"]
    lines = [
        "Provider summary",
        f"Text calls: {counts['text_calls']}",
        f"Vision calls: {counts['vision_calls']}",
        f"Repair calls: {counts['repair_calls']}",
        f"Capability probes: {counts['capability_probes']}",
    ]
    for name, item in summary["providers"].items():
        lines.extend([
            name,
            f"  attempts: {item['attempts']}",
            f"  successes: {item['successes']}",
            f"  failures: {item['failures']}",
            f"  p50/p95 latency: {item['p50_latency_ms']}/{item['p95_latency_ms']} ms",
        ])
    lines.append(f"Failovers: {summary['failovers']}")
    lines.append(f"Repeated unchanged evidence: {summary['unchanged_evidence_calls']}")
    lines.append(f"Malformed event lines: {summary['malformed_event_lines']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON only")
    args = parser.parse_args()
    summary = summarize(args.log)
    if not args.json:
        print(_human(summary))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
