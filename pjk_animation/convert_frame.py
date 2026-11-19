#!/usr/bin/env python3
"""Read one PALM time slice and write a coordinate-preserving temporary VTK grid."""

import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np


SPECIES = ("kc_s1", "kc_s2")


def describe_grid(dataset):
    if any(name not in dataset.variables for name in (*SPECIES, "time")):
        raise ValueError("Expected PALM scalar variables kc_s1, kc_s2 and time")
    dimensions = dataset[SPECIES[0]].dimensions
    if len(dimensions) != 4 or dimensions[0] != "time":
        raise ValueError(f"Expected (time,z,y,x), found {dimensions}")
    z_name, y_name, x_name = dimensions[1:]
    if not y_name.startswith("y") or not x_name.startswith("x"):
        raise ValueError(f"Unexpected spatial dimensions: {dimensions}")
    coords = [coordinate(dataset, name).astype("<f8", copy=False)
              for name in (x_name, y_name, z_name)]
    for name in SPECIES:
        if dataset[name].dimensions != dimensions:
            raise ValueError("Species are not on the same grid")
    return coords


def coordinate(dataset, name, minimum=2):
    """Read a finite, strictly increasing NetCDF coordinate axis."""
    variable = dataset.variables.get(name)
    if variable is None or variable.dimensions != (name,):
        raise ValueError(f"Expected a one-dimensional coordinate: {name}")
    values = np.ma.asarray(variable[:], dtype=float).filled(np.nan)
    if (len(values) < minimum or not np.all(np.isfinite(values))
            or not np.all(np.diff(values) > 0)):
        raise ValueError(f"Expected a finite increasing coordinate: {name}")
    return values


def scalar_array(variable, index):
    array = np.ma.filled(variable[index], 0.0).astype("<f4", copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError("Non-finite non-missing scalar values")
    return np.ascontiguousarray(array)


def write_frame(source, index, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    with netCDF4.Dataset(source) as dataset:
        coords = describe_grid(dataset)
        nx, ny, nz = map(len, coords)
        times = coordinate(dataset, "time", minimum=1)
        if not 0 <= index < len(times):
            raise IndexError(index)
        header = (
            "# vtk DataFile Version 3.0\nPALM scalar snapshot\nBINARY\n"
            f"DATASET RECTILINEAR_GRID\nDIMENSIONS {nx} {ny} {nz}\n"
        )
        summary = {
            "index": index,
            "time": float(times[index]),
            "shape": [nz, ny, nx],
            "origin_z": float(getattr(dataset, "origin_z", 0)),
        }
        with destination.open("xb") as stream:
            stream.write(header.encode("ascii"))
            for axis, coordinates in zip("XYZ", coords):
                stream.write(f"{axis}_COORDINATES {len(coordinates)} double\n".encode("ascii"))
                write_big_endian(stream, coordinates, ">f8")
            stream.write(f"POINT_DATA {nx * ny * nz}\n".encode("ascii"))
            for name in SPECIES:
                array = scalar_array(dataset[name], index)
                summary[name] = {
                    "min": float(array.min()),
                    "max": float(array.max()),
                    "positive_points": int(np.count_nonzero(array > 0)),
                    "units": getattr(dataset[name], "units", "unknown"),
                    "top_max": float(array[-1].max()),
                    "edge_max": float(max(
                        array[:, 0].max(), array[:, -1].max(),
                        array[:, :, 0].max(), array[:, :, -1].max(),
                    )),
                }
                stream.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n".encode("ascii"))
                write_big_endian(stream, array, ">f4")
                del array
    return summary


def write_big_endian(stream, array, dtype):
    """Write the legacy VTK binary byte order without a full-array copy."""
    data = array.ravel()
    chunk = 1024 * 1024
    for offset in range(0, data.size, chunk):
        stream.write(memoryview(data[offset:offset + chunk].astype(dtype)).cast("B"))
    stream.write(b"\n")


def make_static(source, destination, stride=8, *, xy_offset):
    with netCDF4.Dataset(source) as dataset:
        if not {"zt", "lad", "x", "y", "zlad"} <= dataset.variables.keys():
            raise ValueError("Expected PIDS_STATIC variables zt, lad, x, y and zlad")
        dims = dataset["zt"].dimensions
        if dims not in (("x", "y"), ("y", "x")):
            raise ValueError(f"Unknown terrain dimensions {dims}")
        if dataset["lad"].dimensions != ("zlad", "y", "x"):
            raise ValueError("Expected LAD dimensions (zlad, y, x)")
        full_terrain = np.ma.asarray(dataset["zt"][:], dtype=float).filled(np.nan)
        if not np.all(np.isfinite(full_terrain)):
            raise ValueError("Terrain contains missing or non-finite values")
        origin_z = float(full_terrain.min())
        terrain = full_terrain[::stride, ::stride] - origin_z
        if dims == ("x", "y"):
            terrain = terrain.T
        x = coordinate(dataset, "x")[::stride] + xy_offset[0]
        y = coordinate(dataset, "y")[::stride] + xy_offset[1]
        heights = np.zeros(terrain.shape)
        for level, height in enumerate(dataset["zlad"][:]):
            if np.ma.is_masked(height) or not np.isfinite(height):
                raise ValueError("LAD heights must be finite")
            lad = np.ma.filled(dataset["lad"][level, ::stride, ::stride], 0)
            heights[lad > 0] = float(height)
        with Path(destination).open("xb") as stream:
            np.savez_compressed(
                stream, x=x, y=y, terrain=terrain,
                canopy_height=heights, origin_z=origin_z,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--static-xy-offset", nargs=2, type=float, metavar=("X", "Y"))
    args = parser.parse_args()
    if args.static:
        if args.static_xy_offset is None:
            parser.error("--static requires --static-xy-offset X Y")
        make_static(args.source, args.destination, xy_offset=args.static_xy_offset)
    else:
        summary = write_frame(args.source, args.index, args.destination)
        Path(args.destination + ".json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
