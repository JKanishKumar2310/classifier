"""DEPRECATED legacy 2023 training entrypoint; wired to src/train_v2.py.

Historically trained on 2023 SIDERITE vs. COCONUT (n=1,250) without MIBiG hard
negatives or Chelation2D features. Delegating to train_v2.main() ensures running
this script will not silently overwrite production v2 models with 2023 models.
"""

from train_v2 import main as train_v2_main


def main() -> None:
    print("[DEPRECATED] src/train_final.py now delegates to src/train_v2.py.")
    train_v2_main()


if __name__ == "__main__":
    main()
