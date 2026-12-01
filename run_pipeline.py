#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simple entry point for running PyGVAMP pipeline
"""

import sys

from pygv.pipe.master_pipeline import main

if __name__ == "__main__":
    sys.exit(main())
