"""Same-seed generation through generate_paper_dataset with the batched kernel or the JAX GL2 path (same law).

    uv run --no-sync outputs/kernel_dataset_20261121/generate_check.py {kernel,jax} FAMILY OUTPUT GROUP...
"""
import sys

sys.path.insert(0, "/home/johnma/dno-fno")
from scripts import generate_paper_dataset  # noqa: E402
from solver.gen_data.pipeline import trajectory_config  # noqa: E402

path, family, output, *groups = sys.argv[1:]
numerics = trajectory_config.PAPER_ROLLOUT_NUMERICS
numerics[family] = numerics[family]._replace(batched_kernel=path == "kernel", gl2_iteration_cap=5)
generate_paper_dataset.main(["--family", family, "--groups", *groups, "--num-simulations", "128", "--seed",
                             "2026112199", "--output-root", output, "--batch-size", "128", "--solver-batch-size", "128",
                             "--gpu"])
