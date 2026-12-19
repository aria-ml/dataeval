"""NFR-3: public type completeness must stay above 90%.

pyright exits 1 when it reports any diagnostic, so the score is read from its JSON report rather than from the exit
code.
"""

import json
import subprocess
import sys


def completeness(report: str) -> float:
    return json.loads(report)["typeCompleteness"]["completenessScore"]


def gate(score: float) -> "str | None":
    """The failure message when `score` is 90% or below, else None."""
    return f"Type completeness {score:.1%} is not above the 90% required by NFR-3" if score <= 0.9 else None


def main() -> int:
    run = subprocess.run(
        ["pyright", "--ignoreexternal", "--verifytypes", "dataeval", "--outputjson"], capture_output=True, text=True
    )
    if run.returncode not in (0, 1):
        sys.stderr.write(run.stderr)
        return run.returncode
    score = completeness(run.stdout)
    print(f"Type completeness: {score:.1%}")
    if message := gate(score):
        print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
