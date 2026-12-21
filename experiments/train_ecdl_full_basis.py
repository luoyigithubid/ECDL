"""Train ECDL with a full sampled mother-atom basis."""

from _common import run_training


if __name__ == "__main__":
    run_training("ECDL", basis_mode="full")
