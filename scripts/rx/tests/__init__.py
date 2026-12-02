"""rx unit suites. Run: python3 -m unittest discover -s scripts/rx/tests -t scripts"""

import os

os.environ.setdefault("RX_TEST_SEAMS", "1")  # the pointer `ssh_base` stub is honored only under this variable
os.environ.setdefault(
    "RX_TEST_SEAMS_QUIET", "1"
)  # keeps the seam notice out of captured stderr; the test of the notice unsets it
