#!/bin/zsh
cd "${0:A:h}"
for demo_python in python3.14 python3.13 python3.12 /opt/miniconda3/bin/python3.14 python3; do
    if command -v "$demo_python" >/dev/null 2>&1 && "$demo_python" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
        exec "$demo_python" demo.py "$@"
    fi
done
echo "Python 3.12+ is required. Install Python, then run: python3 demo.py"
exit 1
