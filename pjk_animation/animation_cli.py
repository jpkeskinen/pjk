#!/usr/bin/env python3
"""Plan, submit and inspect bounded PALM animation runs on Roihu CPU."""

import argparse
import datetime
import difflib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parent
SCHEMA = 1
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED",
          "SUSPENDED", "RESIZING", "SIGNALING", "STAGE_OUT"}
FAILED = {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
          "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED"}


def command(*args):
    """Run a local tool without interpreting arguments as shell text."""
    return subprocess.check_output(args, text=True, timeout=60).strip()


def digest(value):
    """Hash canonical JSON so human and JSON views approve the same plan."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def identity(path, content=False):
    """Identify large inputs without reading their full contents."""
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    info = path.stat()
    result = {"path": str(path), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    if content:
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def integer(value, name):
    """Validate positive integer resource requests."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def resource(request):
    """Calculate the cap from requested resources and wall time."""
    partition = request["partition"]
    nodes, ranks, cpus, memory, minutes = (
        integer(request[k], k) for k in ("nodes", "ranks", "cpus", "memory_gib", "minutes")
    )
    limits = {"test": (2, 15, 744), "small": (1, 4320, 1500),
              "medium": (6, 2160, 744)}
    if partition not in limits:
        raise ValueError(f"Unsupported CPU partition: {partition}")
    max_nodes, max_minutes, max_memory = limits[partition]
    if (nodes > max_nodes or minutes > max_minutes or memory > max_memory
            or ranks % nodes or ranks // nodes * cpus > 384):
        raise ValueError(f"Invalid allocation: {request}")
    rate = 288 * nodes if partition == "medium" else max(
        0.75 * ranks * cpus, 0.375 * memory * nodes
    )
    return {**request, "maximum_bu": math.ceil(rate * minutes / 60 * 100) / 100}


def replace_exact(original, edits):
    """Apply explicit, reviewed source replacements without dropping namelist keys."""
    for edit in edits:
        before, after = edit["before"], edit["after"]
        if not before or original.count(before) != 1:
            raise ValueError(f"Expected exactly one occurrence of {before!r}")
        original = original.replace(before, after, 1)
    return original


def published(path, value):
    """Publish JSON atomically on the run filesystem."""
    temp = path.with_suffix(".pending")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def read_json(path):
    """Load a run record."""
    return json.loads(path.read_text(encoding="utf-8"))


def plan(profile_path, run_dir, mode, scalar=None):
    """Build the reviewable payload without submitting jobs."""
    profile = tomllib.loads(Path(profile_path).read_text(encoding="utf-8"))
    if profile["schema"] != SCHEMA or profile["adapter"] != "palm24-masked-two-scalar":
        raise ValueError("Unsupported profile schema or PALM adapter")
    case = profile["case"]
    site = profile["site"]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+/-]*", site["control_module"]):
        raise ValueError("Invalid Roihu control Python module")
    sampling = profile["sampling"]
    limits = profile["limits"]
    stages = {"pilot": ("palm", "pilot_review"), "production": ("palm", "render", "encode"),
              "existing": ("render", "encode")}[mode]
    inputs = {"static": identity(case["static"])}
    if mode == "existing":
        inputs["scalar"] = identity(scalar)
    else:
        inputs.update({key: identity(case[key], key in {"parin", "envpar", "executable"})
                       for key in ("parin", "envpar", "executable", "precursor")})
        if not os.access(inputs["executable"]["path"], os.X_OK):
            raise ValueError("PALM executable is not executable")
    tools = {name: identity(ROOT / name, True) for name in (
        "__init__.py", "commands.py",
        "animation_cli.py", "toolkit_stage.sh", "toolkit_artifacts.py",
        "audit_output.py", "convert_frame.py", "render_frames.py",
    )}
    tools["pjk.py"] = identity(ROOT.parent / "pjk.py", True)
    requests = {}
    for stage in stages:
        key = "pilot" if stage == "palm" and mode == "pilot" else stage
        requests[stage] = resource(profile["resources"][key])
        if stage != "palm" and (requests[stage]["nodes"], requests[stage]["ranks"]) != (1, 1):
            raise ValueError(f"{stage} requires a single task on one node")
    if not re.fullmatch(r"project_\d+", site["account"]):
        raise ValueError("Expected a CSC project account")
    if not Path(run_dir).is_absolute():
        raise ValueError("Run directory must be an absolute Roihu path")
    duration = integer(sampling["pilot_seconds" if mode == "pilot" else "seconds"], "seconds")
    interval = sampling["interval"]
    if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("Output interval must be positive and finite")
    dimensions = sampling["shape_upper"]
    if len(dimensions) != 3:
        raise ValueError("Expected three output size bounds")
    payload = math.prod(integer(value, "shape") for value in dimensions) * 8
    records = math.ceil(duration / interval) + 3
    if mode == "existing":
        import netCDF4
        from .convert_frame import coordinate, describe_grid

        with netCDF4.Dataset(inputs["scalar"]["path"]) as dataset:
            describe_grid(dataset)
            coordinate(dataset, "time", minimum=1)
            for name in ("kc_s1", "kc_s2"):
                shape = dataset[name].shape
                if (len(shape) != 4 or shape[0] > records
                        or any(a > b for a, b in zip(shape[:0:-1], dimensions))):
                    raise ValueError(f"{name} exceeds the reviewed frame envelope")
    storage = integer(limits["overhead_bytes"], "overhead") + records * 9_000_000
    if mode != "existing":
        storage += records * payload
    if storage > integer(limits["storage_bytes"], "storage limit"):
        raise ValueError("Persistent storage cap exceeded")
    compute = math.fsum(request["maximum_bu"] for request in requests.values())
    if compute > integer(limits["cpu_bu"], "CPU BU limit"):
        raise ValueError("CPU BU cap exceeded")
    namelists = {}
    changes = {}
    if mode != "existing":
        replacements = {"@DURATION@": str(duration), "@INTERVAL@": str(interval)}
        for key in ("parin", "envpar"):
            original = Path(inputs[key]["path"]).read_text(encoding="utf-8")
            edited = replace_exact(original, profile.get("edits", {}).get(key, []))
            if key == "parin" and "runtime_parameters" in profile:
                edited, count = re.subn(
                    r"(?ms)^&runtime_parameters\b.*?^[ \t]*/[ \t]*$",
                    lambda _: profile["runtime_parameters"].strip(), edited,
                )
                if count != 1:
                    raise ValueError("Expected exactly one runtime_parameters block")
            for token, value in replacements.items():
                edited = edited.replace(token, value)
            namelists[key] = edited
            changes[key] = "".join(difflib.unified_diff(
                original.splitlines(True), edited.splitlines(True), key, f"animation/{key}"
            ))
        grid_steps = validate_namelists(namelists, requests["palm"], sampling, duration)
        if mode == "pilot":
            namelists["parin"], reference_bytes = add_reference(
                namelists["parin"], sampling["native_region"], grid_steps, duration
            )
            changes["parin"] = "".join(difflib.unified_diff(
                Path(inputs["parin"]["path"]).read_text(encoding="utf-8").splitlines(True),
                namelists["parin"].splitlines(True), "parin", "animation/parin",
            ))
            storage += reference_bytes
            if storage > limits["storage_bytes"]:
                raise ValueError("Native reference exceeds the persistent storage cap")
    scene = profile["scene"]
    if (not scene.get("thresholds") or any(type(x) not in (int, float)
            or not math.isfinite(x) or x <= 0 for x in scene["thresholds"])):
        raise ValueError("Scene requires finite positive thresholds")
    offsets = scene.get("static_xy_offset_metres")
    if (not isinstance(offsets, list) or len(offsets) != 2 or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in offsets)):
        raise ValueError("Scene requires two finite static_xy_offset_metres values")
    validation_key = digest({
        "inputs": inputs, "tools": tools, "edits": profile.get("edits"), "site": site,
        "scene": scene,
        "runtime_parameters": profile.get("runtime_parameters"),
        "sampling": {k: v for k, v in sampling.items() if k != "seconds"},
        "ranks": profile["resources"]["palm"]["ranks"],
    })
    return {
        "schema": SCHEMA, "mode": mode, "run_dir": str(Path(run_dir).resolve()),
        "inputs": inputs, "tools": tools, "site": site, "scene": scene,
        "validation_key": validation_key, "namelists": namelists, "changes": changes,
        "requests": requests, "stages": stages, "duration": duration,
        "interval": interval, "records_upper": records,
        "shape_upper": dimensions,
        "storage_upper_bytes": storage, "local_temp_upper_bytes": payload + 16_000_000,
        "compute_upper_bu": compute, "limits": limits,
    }


def validate_namelists(namelists, allocation, sampling, duration):
    """Reject model configurations outside the supported bounded adapter."""
    parin = namelists["parin"]

    def field(name, text=parin):
        matches = re.findall(rf"(?im)^\s*{name}\s*=\s*([^!,\n]+)", text)
        if len(matches) != 1:
            raise ValueError(f"Expected one supported assignment: {name}")
        return matches[0].strip().lower()

    nx, ny, nz = (int(field(key)) for key in ("nx", "ny", "nz"))
    npex, npey = (int(field(key)) for key in ("npex", "npey"))
    if (min(npex, npey, nx, ny, nz) < 1 or (nx + 1) % npex or (ny + 1) % npey
            or npex * npey != allocation["ranks"]):
        raise ValueError("MPI decomposition does not fit the case grid or job request")
    if (field("initializing_actions").strip("'\"") != "cyclic_fill"
            or field("write_binary", namelists["envpar"]) not in {".f.", ".false."}
            or int(field("netcdf_data_format")) != 3
            or float(field("end_time")) != duration):
        raise ValueError("Adapter requires cyclic_fill, no checkpoint and serial NetCDF-4")
    clean = re.sub(r"(?m)!.*$", "", parin)
    masks = re.findall(r"(?im)^\s*data_output_masks\s*\(([^)]*)\)\s*=\s*([^\n]+)", clean)
    if (len(masks) != 1 or masks[0][0].replace(" ", "") != "1,:"
            or re.findall(r"['\"]([^'\"]+)['\"]", masks[0][1]) != ["kc_s1", "kc_s2"]
            or re.search(r"(?im)^\s*(data_output|data_output_user|data_output_masks_user)\s*(\(|=)", clean)
            or re.search(r"(?im)^\s*mask_(scale_[xyz]|k_over_surface)\b", clean)
            or float(field(r"dt_domask\s*\(1\)")) != sampling["interval"]):
        raise ValueError("Adapter requires exactly one kc_s1/kc_s2 mask and no ordinary output")
    physical_steps = [float(field(axis)) for axis in ("dx", "dy", "dz")]
    for axis, step, upper in zip("xyz", physical_steps, sampling["shape_upper"]):
        match = re.findall(rf"(?im)^\s*mask_{axis}_loop\s*\(1,:\)\s*=\s*([^\n]+)", clean)
        if len(match) != 1 or re.search(rf"(?im)^\s*mask_{axis}\s*\(", clean):
            raise ValueError(f"Expected an explicit mask_{axis}_loop only")
        start, end, stride = map(float, match[0].strip().rstrip(",").split(","))
        if not 0 <= start < end or stride < step:
            raise ValueError("Mask loops require nonnegative ordered bounds and positive strides")
        if axis == "z":
            # PALM converts the stretched-z loop to an index stride using dz(1).
            bound = (nz + 1) // math.floor(stride / step + 0.5) + 1
        else:
            start_index = max(0, math.floor(start / step))
            end_index = math.floor(end / step)
            max_index = nx if axis == "x" else ny
            if end_index > max_index:
                raise ValueError(f"Mask exceeds {axis} domain")
            bound = (end_index - start_index) // math.floor(stride / step + 0.5) + 1
        if bound > upper:
            raise ValueError(f"Mask size bound for {axis} requires at least {bound} points")
    return physical_steps


def add_reference(parin, region, steps, duration):
    """Request a native-grid reference over a bounded region at the pilot end."""
    lines = ["    data_output_masks(2,:) = 'kc_s1', 'kc_s2',",
             f"    dt_domask(2) = {float(duration)},", "    skip_time_domask(2) = 0.0,"]
    points = 1
    for axis, step, extent in zip("xyz", steps, region, strict=True):
        begin, end = extent
        if not (math.isfinite(begin) and math.isfinite(end) and 0 <= begin < end):
            raise ValueError("Invalid native-reference region")
        points *= math.ceil((end - begin) / step) + 2
        lines.append(f"    mask_{axis}_loop(2,:) = {begin}, {end}, {step},")
    sizes = 3 * points * 8 + 5_000_000  # Includes record and file overhead.
    if sizes > 5_000_000_000:
        raise ValueError("Native reference must have a bounded subdomain")
    pattern = r"(?ms)(^&runtime_parameters\b.*?)(^[ \t]*/[ \t]*$)"
    updated, count = re.subn(pattern, lambda m: m[1] + "\n".join(lines) + "\n" + m[2], parin)
    if count != 1:
        raise ValueError("Expected one runtime_parameters block for the native reference")
    return updated, sizes


def slurm_args(payload, stage, attempt, predecessor=None):
    """Translate a reviewed stage into Slurm arguments."""
    request = payload["requests"][stage]
    root = Path(payload["run_dir"])
    name = f"pa-{digest(payload)[:14]}-{stage}-{attempt}"
    args = [
        "sbatch", "--parsable", f"--job-name={name}", "--no-requeue",
        f"--account={payload['site']['account']}", f"--partition={request['partition']}",
        f"--nodes={request['nodes']}", f"--ntasks={request['ranks']}",
        f"--ntasks-per-node={request['ranks'] // request['nodes']}",
        f"--cpus-per-task={request['cpus']}", f"--mem={request['memory_gib']}G",
        f"--time={request['minutes']}", f"--chdir={root}",
        f"--output={root}/%x-%j.out", f"--error={root}/%x-%j.err",
    ]
    if request["partition"] == "medium":
        args.append("--exclusive")
    if predecessor:
        args.extend([f"--dependency=afterok:{predecessor}", "--kill-on-invalid-dep=yes"])
    script = Path(payload["tools"]["toolkit_stage.sh"]["path"])
    return [*args, str(script), stage, str(attempt), str(script.parent.parent),
            payload["site"]["control_module"]]


def scheduler_state(job_id):
    """Return a known terminal or live state; never assume missing means failed."""
    try:
        active = command("squeue", "-h", "-j", job_id, "-o", "%T")
    except subprocess.CalledProcessError:
        active = ""
    if active:
        return active.splitlines()[0]
    rows = command("sacct", "-X", "-n", "-P", "-j", job_id, "-o", "JobIDRaw,State")
    for row in rows.splitlines():
        key, state = row.split("|", 1)
        if key == job_id:
            return state.split()[0].rstrip("+")
    return "UNKNOWN"


def reconcile(name, started):
    """Recover a Slurm ID by exact attempt name, or fail closed."""
    rows = command("squeue", "-h", "-u", str(os.getuid()), "-n", name, "-o", "%j|%i")
    records = command("sacct", "-X", "-n", "-P", "-u", str(os.getuid()),
                      "-S", started, "-o", "JobName%100,JobIDRaw")
    ids = {row.split("|")[1] for row in (rows + "\n" + records).splitlines()
           if row.startswith(name + "|")}
    if len(ids) != 1 or not next(iter(ids)).isdigit():
        raise ValueError(f"Ambiguous submission {name}; reconcile with Slurm before retrying")
    return ids.pop()


def site_preflight(payload, additional_bu):
    """Require a CPU login and fresh conservative CSC accounting information."""
    if not command("hostname", "-s").startswith("roihu-cpu-login"):
        raise ValueError("Submit from a Roihu CPU login node")
    account = payload["site"]["account"]
    root = Path(payload["run_dir"])
    if not root.is_relative_to(Path("/scratch") / account):
        raise ValueError("Run directory is not under the selected account's scratch")
    quota = command("csc-workspaces")
    match = re.search(rf"(?m)^/scratch/{re.escape(account)}\s+([\d.]+[KMGTPE]?)/([\d.]+[KMGTPE]?)", quota)
    if not match:
        raise ValueError("Could not establish fresh CSC scratch quota")

    def bytes_value(value):
        suffix = value[-1]
        factor = 1000 ** ("KMGTPE".index(suffix) + 1) if suffix in "KMGTPE" else 1
        digits = value[:-1] if factor != 1 else value
        rounding = factor * 10 ** -len(digits.partition(".")[2])
        return float(digits) * factor, rounding

    used, used_rounding = bytes_value(match[1])
    total, total_rounding = bytes_value(match[2])
    if total - used - used_rounding - total_rounding < payload["storage_upper_bytes"]:
        raise ValueError("Insufficient conservatively estimated project scratch headroom")
    balances = command("csc-projects")
    block = re.search(rf"(?ms)^Project: {re.escape(account)}\s*\n(.*?)(?=^Project:|\Z)", balances)
    cpu = re.search(r"(?m)^CPU BU:\s+\d+\s+\d+\s+(\d+)", block[1]) if block else None
    if not cpu or int(cpu[1]) < additional_bu:
        raise ValueError("Could not establish sufficient project CPU BU balance")
    for stage in payload["stages"]:
        args = slurm_args(payload, stage, 1)
        command(args[0], "--test-only", *args[2:])


def validate_inputs(payload):
    """Require fresh input and tool identities before a billable action."""
    for entry in [*payload["inputs"].values(), *payload["tools"].values()]:
        if identity(entry["path"], "sha256" in entry) != entry:
            raise ValueError(f"Input or tool changed since planning: {entry['path']}")


def load_run(root):
    """Read immutable plan and verify the approval fingerprint."""
    manifest = read_json(root / "plan.json")
    payload = manifest["plan"]
    if manifest["approval_id"] != digest(payload) or Path(payload["run_dir"]) != root:
        raise ValueError("Manifest identity or run directory mismatch")
    return manifest


def submit(root, approval, resume):
    """Submit missing stages, recording the intent before each scheduler call."""
    with (root / ".submit.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = load_run(root)
        if approval != manifest["approval_id"]:
            raise ValueError("Supply the exact reviewed manifest ID with --approve")
        payload = manifest["plan"]
        validate_inputs(payload)
        ledger_file = root / "jobs.json"
        ledger = read_json(ledger_file) if ledger_file.exists() else {}
        if ledger and not resume:
            raise ValueError("Submission already attempted; use status or explicitly approved resume")
        if payload["mode"] == "production":
            evidence = payload["pilot_evidence"]
            if identity(evidence["path"], True) != evidence:
                raise ValueError("Reviewed pilot evidence changed")
        states = {}
        for stage, attempts in ledger.items():
            record = attempts[-1]
            if not record.get("job_id"):
                record["job_id"] = reconcile(record["name"], record["started"])
                published(ledger_file, ledger)
            states[stage] = scheduler_state(record["job_id"])
            if states[stage] not in ACTIVE | FAILED | {"COMPLETED"}:
                raise ValueError(f"Unknown scheduler state for {record['job_id']}; stop and reconcile")
        missing = [stage for stage in payload["stages"]
                   if states.get(stage) not in ACTIVE | {"COMPLETED"}]
        reserved = sum(len(attempts) * payload["requests"][stage]["maximum_bu"]
                       for stage, attempts in ledger.items())
        additional = sum(payload["requests"][stage]["maximum_bu"] for stage in missing)
        if reserved + additional > payload["limits"]["cpu_bu"]:
            raise ValueError("Prior reservations plus requested attempts exceed run CPU BU cap")
        # Retained failed attempts are never deleted to make room for a retry.
        retries = sum(stage in ledger for stage in missing) + sum(
            max(0, len(attempts) - 1) for attempts in ledger.values()
        )
        if (retries + 1) * payload["storage_upper_bytes"] > payload["limits"]["storage_bytes"]:
            raise ValueError("Retained and requested attempts exceed the storage cap")
        for index, stage in enumerate(payload["stages"]):
            if stage in missing and any(states.get(child) in ACTIVE
                                        for child in payload["stages"][index + 1:]):
                raise ValueError("Wait for dependent attempts to reach terminal states before retrying")
        if not missing:
            return ledger
        site_preflight(payload, additional)
        predecessor = None
        for stage in payload["stages"]:
            if stage in missing:
                attempts = ledger.setdefault(stage, [])
                args = slurm_args(payload, stage, len(attempts) + 1, predecessor)
                record = {
                    "name": args[2].split("=", 1)[1],
                    "started": datetime.date.today().isoformat(),
                    "job_id": None,
                }
                attempts.append(record)
                published(ledger_file, ledger)
                job_id = command(*args).split(";")[0]
                if not job_id.isdigit():
                    raise ValueError(f"Unrecognized sbatch result for {record['name']}")
                record["job_id"] = job_id
                published(ledger_file, ledger)
            predecessor = ledger[stage][-1]["job_id"]
            if states.get(stage) == "COMPLETED":
                predecessor = None
        return ledger


def prepare(args):
    """Create review artifacts and isolated launch inputs."""
    root = Path(args.run).resolve()
    mode = "existing" if args.action == "render-existing" else args.mode
    payload = plan(args.profile, root, mode, getattr(args, "scalar", None))
    if mode == "production":
        if not args.pilot_review:
            raise ValueError("Production requires --pilot-review")
        evidence = identity(args.pilot_review, True)
        review = read_json(Path(evidence["path"]))
        if review.get("validation_key") != payload["validation_key"] or review.get("accepted") is not True:
            raise ValueError("Pilot review is missing, rejected or does not match the case")
        pilot = load_run(Path(evidence["path"]).parent)["plan"]
        if pilot["mode"] != "pilot" or pilot["validation_key"] != review["validation_key"]:
            raise ValueError("Pilot review is not backed by a matching pilot run")
        payload["pilot_evidence"] = evidence
    manifest = {"schema": SCHEMA, "approval_id": digest(payload), "plan": payload}
    root.mkdir(parents=True, exist_ok=False)
    published(root / "scene.json", payload["scene"])
    published(root / "plan.json", manifest)
    return manifest


def parser():
    """Define one interface for interactive users and JSON clients."""
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    for action in ("plan", "render-existing", "submit", "resume", "status", "verify", "accept-pilot"):
        sub = subs.add_parser(action)
        sub.add_argument("run", help="Run directory (the run ID)")
        sub.add_argument("--json", action="store_true", help="Emit versioned JSON")
        if action in {"plan", "render-existing"}:
            sub.add_argument("--profile", required=True)
        if action == "plan":
            sub.add_argument("--mode", choices=("pilot", "production"), default="pilot")
            sub.add_argument("--pilot-review")
        if action == "render-existing":
            sub.add_argument("--scalar", required=True)
        if action in {"submit", "resume"}:
            sub.add_argument("--approve", required=True, help="Reviewed manifest approval ID")
        if action == "accept-pilot":
            sub.add_argument("--reviewed", required=True, help="Human review notes")
    return cli


def dispatch(args):
    """Run the selected operation, preserving common safeguards."""
    root = Path(args.run).resolve()
    if args.action in {"plan", "render-existing"}:
        return prepare(args)
    if args.action in {"submit", "resume"}:
        return {"jobs": submit(root, args.approve, args.action == "resume")}
    if args.action == "verify":
        from .toolkit_artifacts import verify_movie
        return verify_movie(root)
    manifest = load_run(root)
    if args.action == "accept-pilot":
        result = read_json(root / "pilot-result.json")
        payload = manifest["plan"]
        if (payload["mode"] != "pilot" or not args.reviewed.strip()
                or result.get("validation_key") != payload["validation_key"]
                or result.get("passed") is not True):
            raise ValueError("A matching passed pilot and human review notes are required")
        review = {"accepted": True, "validation_key": result["validation_key"], "notes": args.reviewed}
        with (root / "pilot-review.json").open("x", encoding="utf-8") as stream:
            json.dump(review, stream)
        return review
    jobs = read_json(root / "jobs.json") if (root / "jobs.json").exists() else {}
    status = {}
    for stage, attempts in jobs.items():
        job = attempts[-1]
        status[stage] = {**job, "state": scheduler_state(job["job_id"])
                         if job["job_id"] else "NEEDS_RECONCILIATION"}
    return {"run": str(root), "approval_id": manifest["approval_id"], "jobs": status}


def run_action(args):
    """Emit either a human review or a stable JSON response."""
    try:
        result = dispatch(args)
    except (OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as error:
        if args.json:
            print(json.dumps({"schema": SCHEMA, "ok": False, "code": "operation_rejected",
                              "message": str(error)}))
        else:
            print(f"Cannot {args.action}: {error}", file=sys.stderr)
        return 1
    if "plan" in result and not args.json:
        payload = result["plan"]
        print(f"Run: {payload['run_dir']}\nApproval ID: {result['approval_id']}")
        print(f"Maximum: {payload['compute_upper_bu']} CPU BU, "
              f"{payload['storage_upper_bytes'] / 1e9:.2f} GB persistent")
        print(" -> ".join(payload["stages"]))
        for stage, request in payload["requests"].items():
            print(f"  {stage}: {request['partition']}, {request['nodes']} nodes, "
                  f"{request['ranks']} ranks, {request['memory_gib']} GiB/node, "
                  f"{request['minutes']} minutes, {request['maximum_bu']} BU max")
        for label, source in payload["inputs"].items():
            print(f"  {label}: {source['path']}")
        print("".join(payload["changes"].values()))
        print("Full report: plan.json in the run directory")
    elif "jobs" in result and not args.json:
        if "approval_id" in result:
            print(f"Run: {result['run']}\nApproval ID: {result['approval_id']}")
        if not result["jobs"]:
            print("No jobs recorded.")
        for stage, job in result["jobs"].items():
            latest = job[-1] if isinstance(job, list) else job
            print(f"{stage}: {latest.get('job_id') or '-'} "
                  f"{latest.get('state', 'SUBMITTED')}")
    else:
        print(json.dumps({"schema": SCHEMA, "ok": True, **result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(run_action(parser().parse_args()))
