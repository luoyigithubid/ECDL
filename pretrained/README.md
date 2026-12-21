# Pretrained dictionaries

All 70 formal benchmark fits in the source project are preserved in `models/`; the short smoke-test fits are not included. The model tree contains 35 dictionaries for each of the MNIST and SVF datasets, with five dictionary initializations per fit configuration.

| Folder inside each dataset | Dictionary |
|---|---|
| `dl-8`, `dl-64` | Patch DL |
| `cdl-8`, `cdl-64` | Conventional CDL |
| `d4-8` | ECDL-D4, eight regular-representation fields |
| `d8-4`, `d8-8` | ECDL-D8, four or eight regular-representation fields |

Each `s<seed>-<signature>/` folder contains the saved model and its original `run.json` receipt. The `dictionary.npz` and `info.json` files are unmodified; the latter contains the original training configuration, representation specifications and training history. Both baseline variants with and without orbit expansion use the already-trained unexpanded atoms as applicable.

Use the paper runner with `--model-root pretrained/models` to evaluate without retraining. The models were fit with `--device cuda` for ECDL, the configured QR block sizes, and eight threads; baseline training was on CPU. Evaluation can run independently on a CPU or GPU.

For a single-dictionary example, run from the repository root:

```bash
python experiments/evaluate.py --manifest pretrained/mnist_ecdl_d4_seed0.json --data data/paper/mnist/test.npz --task reconstruction
```

For SVF, use `pretrained/svf_ecdl_d4_seed0.json` and `data/paper/svf/test.npz`.

Released model files are frozen inference artifacts rather than resumable optimizer checkpoints.
