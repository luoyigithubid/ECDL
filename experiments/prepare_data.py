"""Prepare fixed data splits once, independently of model seeds."""

import argparse
from ecdl.datasets import prepare_mnist, prepare_sintel
from ecdl.dictionary_io import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="dataset", required=True)
    mnist = sub.add_parser("mnist")
    mnist.add_argument("--raw", default="data/raw/mnist")
    mnist.add_argument("--output", default="data/mnist")
    mnist.add_argument("--train-per-class", type=int, default=100)
    mnist.add_argument("--val-per-class", type=int, default=20)
    mnist.add_argument("--test-per-class", type=int, default=20)
    mnist.add_argument("--mosaics", type=int, default=10)
    mnist.add_argument("--grid", type=int, default=3)
    mnist.add_argument("--cell-size", type=int, default=42)
    mnist.add_argument("--seed", type=int, default=100)
    mnist.add_argument("--download", action="store_true")
    mnist.add_argument(
        "--random-pose", action="store_true",
        help="Use one fixed random rotation/reflection per digit in every split.",
    )
    sintel = sub.add_parser("sintel")
    sintel.add_argument(
        "--raw", required=True, help="Sintel training directory containing flow/."
    )
    sintel.add_argument("--output", default="data/sintel")
    sintel.add_argument(
        "--splits", required=True, help="JSON with disjoint scene lists."
    )
    sintel.add_argument("--crop-size", type=int, default=63)
    sintel.add_argument("--crops-per-frame", type=int, default=2)
    sintel.add_argument("--frames-per-sequence", type=int, default=5)
    sintel.add_argument("--scale", type=float, default=20.0)
    sintel.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    if args.dataset == "mnist":
        path = prepare_mnist(
            args.raw,
            args.output,
            args.train_per_class,
            args.val_per_class,
            args.test_per_class,
            args.seed,
            args.mosaics,
            args.grid,
            args.cell_size,
            args.download,
            random_pose=args.random_pose,
        )
    else:
        path = prepare_sintel(
            args.raw,
            args.output,
            read_json(args.splits),
            args.crop_size,
            args.crops_per_frame,
            args.frames_per_sequence,
            args.scale,
            args.seed,
        )
    print(path)


if __name__ == "__main__":
    main()
