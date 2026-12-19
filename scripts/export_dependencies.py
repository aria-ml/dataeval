"""Regenerate the dependency files exported from pyproject.toml and uv.lock.

The `lock` and `check` tasks share this script, so the two cannot disagree about what "up to date" means. The
commands must match byte for byte, arguments included: both `uv export` and `p2c` record the invoking command line in
the file header, so regenerating with different arguments would differ on the header alone.
"""

import subprocess
import sys
from pathlib import Path

DEVICE_VARIANTS = ["cpu", "cu126", "cu130"]

# Files derived from pyproject.toml + uv.lock and committed alongside them. They are what the pip and conda install
# lanes validate against, so a stale copy means those lanes certify an environment nobody ships.
EXPORTED_DEPENDENCY_FILES = [f"requirements.{variant}.txt" for variant in DEVICE_VARIANTS] + [
    "requirements.dev.txt",
    "environment.yml",
]


def main() -> None:
    for variant in DEVICE_VARIANTS:
        out = Path(f"requirements.{variant}.txt")
        subprocess.run(
            [
                "uv",
                "export",
                "--no-emit-project",
                "--no-dev",
                "--extra",
                variant,
                "--extra",
                "onnx" if variant == "cpu" else f"onnx-{variant}",
                "--extra",
                "opencv",
                "-o",
                str(out),
            ],
            check=True,
        )
        # uv export does not emit index directives; prepend the matching PyTorch index.
        out.write_text(f"--extra-index-url https://download.pytorch.org/whl/{variant}\n{out.read_text()}")

    subprocess.run(
        ["uv", "export", "--no-emit-project", "--extra", "onnx", "--extra", "opencv", "-o", "requirements.dev.txt"],
        check=True,
    )
    subprocess.run(
        [
            "p2c",
            "yaml",
            "--pyproject",
            "pyproject.toml",
            "--python-include",
            "infer",
            "--name",
            "dataeval",
            "--output",
            "environment.yml",
        ],
        check=True,
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
