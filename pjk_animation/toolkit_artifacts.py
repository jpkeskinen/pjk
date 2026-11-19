#!/usr/bin/env python3
"""Run approved compute stages and verify the resulting local movie."""

import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys

from .animation_cli import identity, load_run, published, read_json, validate_inputs


def verify_movie(root):
    """Verify all frames with the caller's local FFmpeg installation."""
    spec = read_json(root / "movie.json")
    movie = root / Path(spec["movie"]).name
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,nb_frames,avg_frame_rate,duration", "-of", "json", str(movie),
    ], text=True))["streams"]
    video, = streams
    expected = (1920, 1080, str(spec["frames"]), "24/1")
    actual = tuple(video[k] for k in ("width", "height", "nb_frames", "avg_frame_rate"))
    if actual != expected or abs(float(video["duration"]) - spec["frames"] / 24) > 0.001:
        raise ValueError(f"Unexpected video metadata: {video}")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "4",
                    "-i", str(movie), "-map", "0:v:0", "-f", "null", "-"], check=True)
    return {"movie": str(movie), "video": video, "decode": "passed"}


def launch(modules, *args, cwd=None):
    """Keep incompatible site module environments in separate processes."""
    script = ("source /usr/share/lmod/9.1.2/init/bash\nmodule purge\nmodule load "
              + shlex.join(modules) + "\nexec " + shlex.join(args))
    subprocess.run(["bash", "-ec", script], check=True, cwd=cwd)


def publish_model(root, plan, attempt):
    """Run PALM in a fresh attempt directory; never overwrite model outputs."""
    target = root / f"model-attempt-{attempt}"
    target.mkdir()
    for key, text in plan["namelists"].items():
        (target / key.upper()).write_text(text, encoding="utf-8")
    for filename, key in (("palm", "executable"), ("BININ", "precursor"), ("PIDS_STATIC", "static")):
        (target / filename).symlink_to(plan["inputs"][key]["path"])
    ranks = plan["requests"]["palm"]["ranks"]
    if int(os.environ["SLURM_NTASKS"]) != ranks:
        raise ValueError("SLURM_NTASKS differs from the reviewed PALM rank count")
    os.environ["OMP_NUM_THREADS"] = "1"
    launch(plan["site"]["palm_modules"], "srun", "--cpu-bind=cores", "./palm", cwd=target)
    scalar = target / "DATA_MASK_NETCDF_M001"
    if not scalar.is_file():
        raise ValueError(f"PALM did not produce {scalar}")
    published(root / "scalar.json", {"path": str(scalar)})


def audit_scalar(root, plan):
    """Check time/coordinate coverage before passing data to ParaView."""
    import numpy as np
    from .audit_output import audit, compare_reference

    source = (plan["inputs"]["scalar"]["path"] if plan["mode"] == "existing"
              else read_json(root / "scalar.json")["path"])
    report = audit(source)
    times = report["times"]
    interval = plan["interval"]
    if (len(times) > plan["records_upper"]
            or any(report["dimensions"][axis] > bound
                   for axis, bound in zip("xyz", plan["shape_upper"]))
            or max(np.diff(times), default=0) > interval * 2
            or (plan["mode"] != "existing"
                and (times[0] > interval * 2 or times[-1] < plan["duration"] - interval))):
        raise ValueError("Output times do not match the reviewed frame envelope")
    if any(v["points_above_0.001"] == 0 for v in report["final"].values()):
        raise ValueError("Expected both scalar species above 0.001 ppm at the final sample")
    threshold = min(plan["scene"]["thresholds"])
    if any(values["top_max"] >= threshold for values in report["final"].values()):
        raise ValueError("Final plume reaches the output top; review vertical coverage")
    if plan["mode"] == "pilot":
        comparison = compare_reference(source, Path(source).with_name("DATA_MASK_NETCDF_M002"))
        for species in comparison["species"].values():
            native = species["native"]["volume_above_threshold"]
            if not any(vol > 0 for vol in native.values()):
                raise ValueError("Native-reference region misses a visible species")
        report["reference_comparison"] = comparison
    published(root / "audit.json", report)
    return source, times


def valid_frame(frame, summary, index, time):
    """Only reuse a complete frame with its matching metadata."""
    if not frame.is_file() or not summary.is_file():
        return False
    with frame.open("rb") as stream:
        header = stream.read(24)
        if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
            return False
        if struct.unpack(">II", header[16:24]) != (1920, 1080):
            return False
        stream.seek(-12, os.SEEK_END)
        if stream.read(12) != b"\x00\x00\x00\x00IEND\xaeB`\x82":
            return False
    data = read_json(summary)
    return data["index"] == index and abs(data["time"] - time) < 1e-8


def render(root, plan, attempt, pilot=False):
    """Cache static inputs by identity and resume valid frame pairs."""
    from .convert_frame import make_static

    source, times = audit_scalar(root, plan)
    if not os.environ.get("TMPDIR") or shutil.disk_usage(os.environ["TMPDIR"]).free < plan["local_temp_upper_bytes"]:
        raise ValueError("Insufficient node-local temporary space")
    frames = root / f"frames-attempt-{attempt}"
    frames.mkdir()
    provenance = {"scalar": identity(source), "scene": plan["scene"]}
    published(frames / "render-input.json", provenance)
    static = root / "static.npz"
    if not static.exists():
        temp = root / f"static-attempt-{attempt}.npz"
        make_static(plan["inputs"]["static"]["path"], temp,
                    xy_offset=plan["scene"]["static_xy_offset_metres"])
        temp.replace(static)
    first = len(times) - 1 if pilot else 0
    modules = plan["site"]["render_modules"]
    cpus = str(plan["requests"]["pilot_review" if pilot else "render"]["cpus"])
    os.environ.update(OMP_NUM_THREADS=cpus, OPENBLAS_NUM_THREADS="1",
                      VTK_SMP_BACKEND_IN_USE="STDThread", VTK_SMP_MAX_THREADS=cpus)
    os.environ.pop("DISPLAY", None)
    base = [
        "srun", "pvbatch", "--force-offscreen-rendering", plan["tools"]["render_frames.py"]["path"],
        source, str(frames), "--static", str(static), "--netcdf-python", sys.executable,
        "--scene", str(root / "scene.json"),
    ]
    pending = []
    for index in range(first, len(times)):
        name = f"frame-{index:05d}"
        candidates = [root / f"frames-attempt-{prior}" for prior in range(attempt - 1, 0, -1)]
        for candidate in candidates:
            receipt = candidate / "render-input.json"
            if not receipt.is_file() or read_json(receipt) != provenance:
                continue
            png, summary = candidate / f"{name}.png", candidate / f"{name}.json"
            if valid_frame(png, summary, index, times[index]):
                (frames / png.name).symlink_to(png)
                (frames / summary.name).symlink_to(summary)
                break
        else:
            pending.append(index)
    if pending:
        # A hole starts a new invocation to avoid overwriting validated frames.
        begin = end = pending[0]
        for index in [*pending[1:], None]:
            if index != end + 1:
                launch(modules, *base, "--start", str(begin), "--stop", str(end + 1))
                begin = index
            end = index
    paths = [frames / f"frame-{i:05d}.png" for i in range(first, len(times))]
    for index, frame in enumerate(paths, first):
        sidecar = frame.with_suffix(".json")
        if not valid_frame(frame, sidecar, index, times[index]):
            raise ValueError(f"Invalid frame pair: {frame}")
    if pilot:
        published(root / "pilot-result.json", {
            "passed": True, "validation_key": plan["validation_key"], "preview": str(paths[-1]),
            "audit": str(root / "audit.json"),
        })
    else:
        published(root / "frames.json", {"directory": str(frames), "frames": len(paths)})


def encode(root, plan, attempt):
    """Publish a movie only after the encoder succeeds."""
    spec = read_json(root / "frames.json")
    movie = root / "animation.mp4"
    receipt = root / "movie.json"
    metadata = {"movie": str(movie), "frames": spec["frames"]}
    if movie.exists():
        if receipt.is_file():
            if read_json(receipt) == metadata:
                return
        elif not movie.is_symlink():
            # The final hard link is created only after the attempt passes its frame check.
            # A matching retained inode proves publication reached that step before interruption.
            for prior in range(1, attempt + 1):
                candidate = root / f"animation-attempt-{prior}.mp4"
                if candidate.is_file() and not candidate.is_symlink() and movie.samefile(candidate):
                    published(receipt, metadata)
                    return
        raise FileExistsError(movie)
    temp = root / f"animation-attempt-{attempt}.mp4"
    launch(plan["site"]["encode_modules"], "srun", "ffmpeg", "-nostdin", "-n", "-framerate",
           "24", "-i", str(Path(spec["directory"]) / "frame-%05d.png"), "-frames:v",
           str(spec["frames"]), "-c:v", "mpeg4", "-q:v", "2", "-threads",
           str(plan["requests"]["encode"]["cpus"]), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(temp))
    probe = (
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=nb_frames", "-of", "csv=p=0", str(temp),
    )
    script = ("source /usr/share/lmod/9.1.2/init/bash\nmodule purge\nmodule load "
              + shlex.join(plan["site"]["encode_modules"]) + "\nexec " + shlex.join(probe))
    count = subprocess.check_output(["bash", "-ec", script], text=True).strip()
    if count != str(spec["frames"]):
        raise ValueError(f"Encoded {count} frames, expected {spec['frames']}")
    movie.hardlink_to(temp)
    published(receipt, metadata)


def main():
    """Run one scheduler-owned stage."""
    _, action, path, stage, attempt = sys.argv
    if action != "stage":
        raise ValueError("Expected stage command")
    root = Path(path).resolve()
    plan = load_run(root)["plan"]
    validate_inputs(plan)
    if read_json(root / "scene.json") != plan["scene"]:
        raise ValueError("Scene settings differ from the approved manifest")
    attempt = int(attempt)
    if stage == "palm":
        publish_model(root, plan, attempt)
    elif stage in {"render", "pilot_review"}:
        render(root, plan, attempt, pilot=stage == "pilot_review")
    elif stage == "encode":
        encode(root, plan, attempt)
    else:
        raise ValueError(f"Unknown stage: {stage}")


if __name__ == "__main__":
    main()
