"""Local orchestration entry point for reference, training, plotting, or all stages."""

from __future__ import annotations

import argparse

from inverse_study import criticality, diffusion, toy, transport
from inverse_study.criticality_reference import generate_reference as criticality_reference
from inverse_study.transport_reference import generate_reference as transport_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("references", "toy", "diffusion", "transport", "criticality", "plots", "local-all"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()
    if args.stage in {"references", "local-all"}:
        print("diffusion reference", diffusion.generate_reference())
        print("transport reference", transport_reference())
        print("criticality reference", criticality_reference())
    if args.stage in {"toy", "local-all"}:
        print(toy.train(args.seed, args.iterations or 5000))
    if args.stage in {"diffusion", "local-all"}:
        print(diffusion.train(args.seed, args.iterations or 3000))
    if args.stage == "transport":
        print(transport.train(args.seed, args.iterations or 6000))
    if args.stage == "criticality":
        print(criticality.train(args.seed, args.iterations or 2500))
    if args.stage == "plots":
        toy.plot(args.seed)
        diffusion.plot(args.seed)
        transport.plot(args.seed)
        criticality.plot(args.seed)


if __name__ == "__main__":
    main()
