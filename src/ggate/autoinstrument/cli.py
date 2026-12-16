"""``ggate-instrument <command> [args]``: run any command with Gate's model-client hooks on.

Works for any Python program the command starts (``python main.py``, ``uvicorn app:app``,
``opentelemetry-instrument python -m agent``): it sets ``GGATE_AUTO_INSTRUMENT=true`` and puts a
``sitecustomize`` on ``PYTHONPATH`` that installs the hooks at interpreter start and then runs any
``sitecustomize`` that was already there.

A script path runs with this interpreter, so ``ggate-instrument main.py`` works where an entry
point list expects a wrapper in front of the script (as AgentCore Runtime does for
``opentelemetry-instrument main.py``).
"""

import os
import shutil
import sys
from pathlib import Path


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    env = dict(os.environ)
    env["GGATE_AUTO_INSTRUMENT"] = "true"
    bootstrap = str(Path(__file__).resolve().parent / "bootstrap")
    # The package itself must stay importable from the bootstrap, wherever it is installed.
    package_root = str(Path(__file__).resolve().parents[2])
    paths = [bootstrap, package_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    executable = shutil.which(argv[0], path=env.get("PATH"))
    if executable is None and (argv[0].endswith(".py") or argv[0] == "-m" or os.path.isfile(argv[0])):
        argv = [sys.executable] + argv
        executable = sys.executable
    os.execve(executable or argv[0], argv, env)
    return 127  # not reached


if __name__ == "__main__":
    sys.exit(main())
