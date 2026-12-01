"""``python -m pygv``: identical to the ``pygvamp`` console script."""
import sys

from pygv.pipe.master_pipeline import main

if __name__ == "__main__":
    sys.exit(main())
