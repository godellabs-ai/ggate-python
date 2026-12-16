"""``python -m ggate.autoinstrument main.py [args]`` or ``python -m ggate.autoinstrument -m pkg [args]``.

Runs an unmodified agent with Gate's model-client hooks installed, in this interpreter. Use it where
only the Python command line can be set, such as a Foundry hosted agent's ``entry_point`` or an
AgentCore Runtime container's ``CMD``.
"""

import os
import runpy
import sys

from . import install


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    os.environ["GGATE_AUTO_INSTRUMENT"] = "true"  # child Python processes are instrumented too
    install()
    if argv[0] == "-m":
        if len(argv) < 2:
            print("ggate.autoinstrument: -m needs a module name", file=sys.stderr)
            return 2
        sys.argv = argv[1:]
        runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = argv
        sys.path.insert(0, os.path.dirname(os.path.abspath(argv[0])))
        runpy.run_path(argv[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
