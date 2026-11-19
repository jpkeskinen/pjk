#!/usr/bin/env pvbatch
"""Render bounded time slices using pvbatch and an external NetCDF Python."""

import argparse
import json
import os
import resource
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from paraview import simple as pv
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints  # pylint: disable=no-name-in-module
from vtkmodules.vtkCommonDataModel import vtkStructuredGrid  # pylint: disable=no-name-in-module

# ParaView generates these proxy constructors from its runtime plugin definitions.
# pylint: disable=no-member,protected-access


def static_surface(view, x, y, elevations, color, opacity):
    xx, yy = np.meshgrid(x, y)
    points = vtkPoints()
    xyz = np.column_stack((xx.ravel(), yy.ravel(), elevations.ravel()))
    points.SetData(numpy_to_vtk(xyz, deep=True))
    grid = vtkStructuredGrid()
    grid.SetDimensions(len(x), len(y), 1)
    grid.SetPoints(points)
    producer = pv.TrivialProducer()
    producer.GetClientSideObject().SetOutput(grid)
    display = pv.Show(producer, view)
    display.ColorArrayName = ["POINTS", ""]
    display.Representation = "Surface"
    display.DiffuseColor = color
    display.Opacity = opacity
    return producer


def configure_scene(static_file, scene=None):
    pv._DisableFirstRenderCameraReset()
    view = pv.CreateView("RenderView")
    view.ViewSize = [1920, 1080]
    view.Background = [0.94, 0.96, 0.98]
    view.UseColorPaletteForBackground = 0
    view.OrientationAxesVisibility = 1
    view.CameraParallelProjection = 1
    scene = scene or {}
    view.CameraPosition = scene.get("camera_position", [-400, -1400, 1830])
    view.CameraFocalPoint = scene.get("camera_focal_point", [1950, 1950, 80])
    view.CameraViewUp = [0, 0, 1]
    view.CameraParallelScale = scene.get("parallel_scale", 900)
    with np.load(static_file) as data:
        origin_z = float(data["origin_z"])
        ground = static_surface(
            view, data["x"], data["y"], data["terrain"],
            [0.56, 0.51, 0.39], 1,
        )
        canopy = data["terrain"] + data["canopy_height"]
        canopy[data["canopy_height"] <= 0] = data["terrain"][data["canopy_height"] <= 0] - 1
        trees = static_surface(view, data["x"], data["y"], canopy, [0.13, 0.30, 0.13], 0.45)
    scale_start = scene.get("scale_start", [1500, 1000, 80])
    scale = pv.Line(Point1=scale_start, Point2=[scale_start[0] + 500, *scale_start[1:]])
    scale_display = pv.Show(scale, view)
    scale_display.ColorArrayName = ["POINTS", ""]
    scale_display.DiffuseColor = [0.05, 0.05, 0.05]
    scale_display.LineWidth = 3
    label = pv.Text()
    display = pv.Show(label, view)
    display.WindowLocation = "Upper Left Corner"
    display.FontSize = 14
    display.Color = [0.08, 0.08, 0.08]
    return view, ground, trees, scale, label, origin_z


def run_frames(args):
    root = Path(__file__).resolve().parent
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    scene = json.loads(Path(args.scene).read_text(encoding="utf-8")) if args.scene else {}
    thresholds = scene.get("thresholds", args.thresholds)
    view, ground, trees, scale, label, origin_z = configure_scene(args.static, scene)
    colors = {"kc_s1": [0.95, 0.32, 0.06], "kc_s2": [0.05, 0.40, 0.95]}
    for index in range(args.start, args.stop):
        destination = output / f"frame-{index:05d}.png"
        if destination.exists():
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(prefix="palm-frame-", dir=os.environ.get("TMPDIR")) as temp:
            grid = Path(temp) / "scalar.vtk"
            subprocess.run(
                [
                    args.netcdf_python, "-I", str(root / "convert_frame.py"),
                    args.source, str(grid), "--index", str(index),
                ],
                check=True,
            )
            summary = json.loads(Path(str(grid) + ".json").read_text(encoding="utf-8"))
            if not np.isclose(summary["origin_z"], origin_z, atol=0.01):
                raise ValueError("Scalar and terrain vertical datums differ")
            reader = pv.LegacyVTKReader(FileNames=[str(grid)])
            reader.UpdatePipeline()
            contours = []
            for species in colors:
                if species not in reader.PointData.keys():
                    raise ValueError(f"VTK reader did not load {species} from {grid}")
                contour = pv.Contour(Input=reader)
                contour.ContourBy = ["POINTS", species]
                contour.Isosurfaces = thresholds
                contour.ComputeNormals = 1
                display = pv.Show(contour, view)
                display.ColorArrayName = ["POINTS", ""]
                display.DiffuseColor = colors[species]
                display.Opacity = 0.38
                contours.append(contour)
            label.Text = (
                f"Scalar release: t = {summary['time']:.2f} s\n"
                f"Orange: {scene.get('s1_label', 's1 (clearing)')}; "
                f"blue: {scene.get('s2_label', 's2 (ditches)')}\n"
                f"Concentrations: {summary['kc_s1']['units']}; "
                f"isosurfaces: {', '.join(map(str, thresholds))}\n"
                "Vegetation: simplified canopy; x = east, y = north, z = up\n"
                "Black reference line: 500 m"
            )
            pv.SaveScreenshot(str(destination), view, ImageResolution=[1920, 1080])
            summary["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            summary["visualization"] = {
                "camera_position": list(view.CameraPosition),
                "camera_focal_point": list(view.CameraFocalPoint),
                "parallel_scale": float(view.CameraParallelScale),
                "thresholds_ppm": thresholds,
                "reference_line_metres": 500,
            }
            (output / f"frame-{index:05d}.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps({"frame": index, **summary}), flush=True)
            for contour in contours:
                pv.Hide(contour, view)
                pv.Delete(contour)
            pv.Delete(reader)
    for item in (ground, trees, scale, label):
        pv.Delete(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--static", required=True)
    parser.add_argument("--scene")
    parser.add_argument("--netcdf-python", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.01, 0.05, 0.2])
    args = parser.parse_args()
    if args.start < 0 or args.stop <= args.start:
        parser.error("Expected 0 <= start < stop")
    run_frames(args)


if __name__ == "__main__":
    main()
