"""Verify coordinate and time-slice preservation in the streaming converter."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import netCDF4
import numpy as np

from .convert_frame import describe_grid, make_static, write_frame


class ConversionTest(unittest.TestCase):
    def test_static_rejects_a_dataset_without_terrain_and_canopy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-static.nc"
            with netCDF4.Dataset(path, "w"):
                pass
            with self.assertRaisesRegex(ValueError, "PIDS_STATIC"):
                make_static(path, path.with_suffix(".npz"), xy_offset=(0, 0))

    def test_static_terrain_transpose_and_model_vertical_datum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "static.nc"
            destination = Path(directory) / "scene.npz"
            with netCDF4.Dataset(path, "w") as dataset:
                for name, length in (("x", 2), ("y", 3), ("zlad", 2)):
                    dataset.createDimension(name, length)
                    variable = dataset.createVariable(name, "f8", (name,))
                    variable[:] = [0, 10] if name == "zlad" else np.arange(length) * 3
                dataset.createVariable("zt", "f4", ("x", "y"))[:] = (
                    np.arange(6).reshape(2, 3) + 100
                )
                lad = dataset.createVariable("lad", "f4", ("zlad", "y", "x"))
                lad[:] = 0
                lad[1, 1, 1] = 1
            make_static(path, destination, stride=1, xy_offset=(1.5, 2.5))
            with np.load(destination) as scene:
                self.assertEqual(float(scene["origin_z"]), 100)
                np.testing.assert_array_equal(scene["terrain"], [[0, 3], [1, 4], [2, 5]])
                self.assertEqual(scene["canopy_height"][1, 1], 10)
                np.testing.assert_array_equal(scene["x"], [1.5, 4.5])
                np.testing.assert_array_equal(scene["y"], [2.5, 5.5, 8.5])

    def test_reads_only_requested_time_and_preserves_nonuniform_z(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.nc"
            destination = Path(directory) / "frame.vtk"
            with netCDF4.Dataset(path, "w") as dataset:
                for name, length in (("time", 2), ("zu", 3), ("y", 2), ("x", 2)):
                    dataset.createDimension(name, length)
                    variable = dataset.createVariable(name, "f8", (name,))
                    variable[:] = [0.75, 2.25, 7.5] if name == "zu" else np.arange(length)
                for name in ("kc_s1", "kc_s2"):
                    variable = dataset.createVariable(
                        name, "f4", ("time", "zu", "y", "x"), fill_value=-9999
                    )
                    variable[0] = 0
                    variable[1] = 0.5
                    variable[1, 0, 0, 0] = -9999
                    variable.units = "ppm"
            script = Path(__file__).with_name("convert_frame.py").resolve()
            result = subprocess.check_output(
                [sys.executable, "-I", str(script), str(path), str(destination), "--index", "1"],
                cwd=directory, text=True,
            )
            summary = json.loads(result)
            self.assertEqual(summary["time"], 1)
            self.assertEqual(summary["shape"], [3, 2, 2])
            self.assertEqual(summary["kc_s1"]["max"], 0.5)
            self.assertEqual(summary["kc_s1"]["positive_points"], 11)
            with netCDF4.Dataset(path) as dataset:
                coords = describe_grid(dataset)
                np.testing.assert_array_equal(coords[2], [0.75, 2.25, 7.5])
            output = destination.read_bytes()
            self.assertIn(b"DATASET RECTILINEAR_GRID", output)
            self.assertIn(b"SCALARS kc_s1 float 1\nLOOKUP_TABLE default\n\x00\x00\x00\x00\x3f\x00\x00\x00", output)
            with self.assertRaises(FileExistsError):
                write_frame(path, 1, destination)


if __name__ == "__main__":
    unittest.main()
