# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""The measurements behind the README's results: python -m bench.run_all, then python -m bench.readme."""

import os

# Set before torch loads. cooling-surrogate's HTTP service calls torch.set_num_threads(1) when it is
# created, but torch hands that to MKL for the calling thread only. The service answers in request
# threads, where MKL would use every core, and a GEMM split over threads can round some outputs
# differently (on Intel Xeon 8370C runners heat removed moved by up to 1e-7 relative). With one MKL
# thread in every thread the service computes as it is configured, the same way as the tools.
os.environ["MKL_NUM_THREADS"] = "1"
