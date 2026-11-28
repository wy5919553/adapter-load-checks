# -*- coding: utf-8 -*-
"""本地跑法（不装包）：python run.py check <文件> [...]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evallint.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
