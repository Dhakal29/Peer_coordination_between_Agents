"""Start the project's ADK Web server without a per-run model-call limit."""

import os
from pathlib import Path
import sys


def main():
    project_dir = Path(__file__).resolve().parent
    adk = Path(sys.executable).parent / 'adk'
    if not adk.is_file():
        raise SystemExit('Use .venv/bin/python run_web.py after installing requirements.txt.')
    os.chdir(project_dir)
    os.execv(str(adk), [str(adk), 'web', '--max_llm_calls', '0', *sys.argv[1:]])


if __name__ == '__main__':
    main()
