#!/usr/bin/env python3
"""Audit completed PALM mask output without loading its complete time axis."""

import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np

from .convert_frame import SPECIES, coordinate, describe_grid, scalar_array


def audit(source):
    with netCDF4.Dataset(source) as dataset:
        coords = describe_grid(dataset)
        times = coordinate(dataset, "time", minimum=1)
        report = {
            "file_bytes": Path(source).stat().st_size,
            "times": times.tolist(),
            "dimensions": dict(zip(("x", "y", "z"), map(len, coords))),
            "coordinate_bounds": [[float(a[0]), float(a[-1])] for a in coords],
            "initial": {},
            "final": {},
        }
        for label, index in (("initial", 0), ("final", len(times) - 1)):
            for name in SPECIES:
                values = scalar_array(dataset[name], index)
                positive = values > 0.001
                report[label][name] = {
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "points_above_0.001": int(positive.sum()),
                    "top_max": float(values[-1].max()),
                    "dtype": str(dataset[name].dtype),
                    "units": getattr(dataset[name], "units", "unknown"),
                }
                if positive.any():
                    # Axis reductions avoid building three full integer index arrays.
                    bounds = []
                    for axis, coordinates in enumerate(coords[::-1]):
                        other_axes = tuple(i for i in range(3) if i != axis)
                        support = np.flatnonzero(positive.any(axis=other_axes))
                        bounds.append([float(coordinates[support[0]]),
                                       float(coordinates[support[-1]])])
                    report[label][name]["plume_bounds_zyx_above_0.001"] = bounds
                del values, positive
    return report


def cell_widths(coordinates):
    edges = np.empty(len(coordinates) + 1)
    edges[1:-1] = (coordinates[:-1] + coordinates[1:]) / 2
    edges[0] = coordinates[0] - (coordinates[1] - coordinates[0]) / 2
    edges[-1] = coordinates[-1] + (coordinates[-1] - coordinates[-2]) / 2
    return np.diff(edges)


def compare_reference(source, reference):
    with netCDF4.Dataset(source) as coarse, netCDF4.Dataset(reference) as native:
        coarse_coords = describe_grid(coarse)
        native_coords = describe_grid(native)
        native_time = float(native["time"][-1])
        coarse_times = np.asarray(coarse["time"][:])
        index = int(np.argmin(np.abs(coarse_times - native_time)))
        if abs(float(coarse_times[index]) - native_time) > 0.3:
            raise ValueError("Reference and coarse snapshots are not simultaneous")
        selections = [
            np.flatnonzero((a >= b[0]) & (a <= b[-1]))
            for a, b in zip(coarse_coords, native_coords)
        ]
        if any(len(selection) < 2 for selection in selections):
            raise ValueError("Reference and coarse grids do not overlap sufficiently")
        selected_coords = [a[s] for a, s in zip(coarse_coords, selections)]
        native_selections = [
            np.flatnonzero((a >= b[0]) & (a <= b[-1]))
            for a, b in zip(native_coords, selected_coords)
        ]
        comparison = {"time": native_time, "species": {}}
        for name in SPECIES:
            coarse_values = scalar_array(coarse[name], index)[np.ix_(*selections[::-1])]
            native_values = scalar_array(native[name], len(native["time"]) - 1)[
                np.ix_(*native_selections[::-1])
            ]
            native_subset_coords = [
                a[s] for a, s in zip(native_coords, native_selections)
            ]
            metrics = {}
            for label, values, coordinates in (
                ("coarse", coarse_values, selected_coords),
                ("native", native_values, native_subset_coords),
            ):
                dx, dy, dz = [cell_widths(a) for a in coordinates]
                weights = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
                metrics[label] = {
                    "concentration_volume": float(np.sum(values * weights)),
                    "volume_above_threshold": {
                        str(threshold): float(np.sum(weights[values >= threshold]))
                        for threshold in (0.01, 0.05, 0.2)
                    },
                    "peak": float(values.max()),
                }
            denominator = metrics["native"]["concentration_volume"]
            metrics["coarse_to_native_concentration_volume_ratio"] = (
                metrics["coarse"]["concentration_volume"] / denominator
                if denominator else None
            )
            comparison["species"][name] = metrics
        comparison["caveat"] = (
            "Approximate cell-width-weighted visual-fidelity diagnostics over the "
            "reference region, not a conservative remapping or scientific mass budget."
        )
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference")
    args = parser.parse_args()
    report = audit(args.source)
    if args.reference:
        report["reference_comparison"] = compare_reference(args.source, args.reference)
    destination = Path(args.output)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
