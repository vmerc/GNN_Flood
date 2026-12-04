import argparse

import torch


def ordered_edges(checks):
    edge_index = checks["edge_index"]
    source, destination = edge_index.to(torch.int64)
    order = (source * checks["is_source"].numel() + destination).argsort()
    return {**checks, "edge_index": edge_index[:, order], "edge_features": checks["edge_features"][:, order]}


def main():
    parser = argparse.ArgumentParser(description="Compare deux pas de rollout E9 entre DGL et PyG.")
    parser.add_argument("reference_dgl")
    parser.add_argument("resultat_pyg")
    args = parser.parse_args()

    reference = ordered_edges(torch.load(args.reference_dgl, map_location="cpu", weights_only=True)["checks"])
    result = ordered_edges(torch.load(args.resultat_pyg, map_location="cpu", weights_only=True))

    for fields, rtol, atol in (
        (("edge_index", "is_source"), 0, 0),
        (("x_phys", "x_src", "y_phys", "edge_features"), 1e-6, 1e-6),
        (("increments", "states"), 1e-4, 1e-5),
    ):
        for field in fields:
            torch.testing.assert_close(
                result[field], reference[field], rtol=rtol, atol=atol,
                msg=lambda error: f"{field}\n{error}",
            )

    print("Parité DGL/PyG vérifiée sur les deux pas de rollout E9.")


if __name__ == "__main__":
    main()
