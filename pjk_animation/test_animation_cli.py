"""Regression tests for reusable animation planning and Slurm handoff."""

import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import netCDF4

from .animation_cli import (
    digest, dispatch, parser, plan, published, replace_exact, scheduler_state,
    slurm_args, submit,
)
from .toolkit_artifacts import encode, render


ROOT = Path(__file__).resolve().parent
CLI = [sys.executable, str(ROOT.parent / "pjk.py"), "animation"]
MODULE = "pjk_animation.animation_cli"
PARIN = """&initialization_parameters
    nx = 31,
    ny = 31,
    nz = 31,
    dx = 1.0,
    dy = 1.0,
    dz = 1.0,
    initializing_actions = 'cyclic_fill',
    mg_cycles = 4,
/
&runtime_parameters
    npex = 2,
    npey = 2,
    end_time = @DURATION@,
    netcdf_data_format = 3,
    data_output_masks(1,:) = 'kc_s1', 'kc_s2',
    dt_domask(1) = @INTERVAL@,
    mask_x_loop(1,:) = 0.5, 30.5, 2.0,
    mask_y_loop(1,:) = 0.5, 30.5, 2.0,
    mask_z_loop(1,:) = 0.5, 30.5, 2.0,
/
"""


class ToolkitTest(unittest.TestCase):
    def setUp(self):
        self.store = tempfile.TemporaryDirectory()
        self.addCleanup(self.store.cleanup)
        self.root = Path(self.store.name)
        self.run = self.root / "run"
        fixture = self.root / "fixture"
        fixture.write_text("test data", encoding="utf-8")
        fixture.chmod(0o700)
        preset = (ROOT / "profiles/palm24-example.toml").read_text(encoding="utf-8")
        self.parin = self.root / "PARIN"
        self.parin.write_text(PARIN, encoding="utf-8")
        envpar = self.root / "ENVPAR"
        envpar.write_text("&envpar\n    write_binary = .F.,\n/\n", encoding="utf-8")
        replacements = {
            "parin": self.parin, "envpar": envpar,
            "precursor": fixture, "executable": fixture, "static": fixture,
        }
        for key, path in replacements.items():
            preset = re.sub(rf'(?m)^{key} = ".*"$', f'{key} = "{path}"', preset)
        self.profile = self.root / "case.toml"
        self.profile.write_text(preset, encoding="utf-8")

    def test_pilot_plan_preserves_physics_and_bounds_reference(self):
        proposal = plan(self.profile, self.run, "pilot")
        self.assertIn("mask_z_loop(2,:) = 0.5, 15.5, 1.0", proposal["namelists"]["parin"])
        self.assertIn("mg_cycles", proposal["namelists"]["parin"])
        self.assertNotIn("mg_cycles", proposal["changes"]["parin"])
        self.assertFalse(self.run.exists())
        launcher = slurm_args(proposal, "palm", 1)
        self.assertEqual(launcher[-2:], [str(ROOT.parent), proposal["site"]["control_module"]])

    def test_ambiguous_edit_is_refused(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            replace_exact("same same", [{"before": "same", "after": "different"}])

    def test_human_and_json_plan_report_same_manifest(self):
        settings = ["--profile", str(self.profile)]
        args = [*CLI, "plan", str(self.run), *settings]
        output = subprocess.check_output(args, cwd=self.root, text=True)
        first = json.loads((self.run / "plan.json").read_text())
        self.assertIn(first["approval_id"], output)
        status = json.loads(subprocess.check_output(
            [*CLI, "status", str(self.run), "--json"], cwd=self.root, text=True
        ))
        self.assertEqual(status["approval_id"], first["approval_id"])
        self.assertEqual(status["run"], str(self.run))
        result = json.loads(subprocess.check_output(
            [*CLI, "plan", str(self.root / "another"), *settings, "--json"], text=True
        ))
        self.assertTrue(result["ok"])
        self.assertEqual(result["approval_id"], digest(result["plan"]))
        self.assertEqual(first["plan"]["requests"], result["plan"]["requests"])

    def test_group_help_does_not_require_animation_runtime_dependencies(self):
        wrapper = (
            "import runpy, sys\n"
            "sys.modules.update(netCDF4=None, paraview=None, vtkmodules=None, fcntl=None)\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        )
        output = subprocess.check_output(
            [sys.executable, "-c", wrapper, *CLI[1:], "--help"], cwd=ROOT.parent, text=True
        )
        self.assertIn("render-existing", output)

    def test_planning_and_approval_failures_do_not_contact_slurm(self):
        args = parser().parse_args(["plan", str(self.run), "--profile", str(self.profile)])
        with patch(f"{MODULE}.command") as scheduler:
            manifest = dispatch(args)
            with self.assertRaisesRegex(ValueError, "exact reviewed"):
                submit(self.run, "incorrect", False)
            self.parin.write_text(PARIN + "\n")
            with self.assertRaisesRegex(ValueError, "changed since planning"):
                submit(self.run, manifest["approval_id"], False)
            scheduler.assert_not_called()
        self.assertFalse((self.run / "jobs.json").exists())

    def test_production_requires_accepted_pilot_with_matching_scene(self):
        settings = ["--profile", str(self.profile)]
        pilot = dispatch(parser().parse_args(["plan", str(self.run), *settings]))
        production = self.root / "production"
        request = ["plan", str(production), *settings, "--mode", "production"]
        with self.assertRaisesRegex(ValueError, "requires --pilot-review"):
            dispatch(parser().parse_args(request))
        published(self.run / "pilot-result.json", {
            "passed": True, "validation_key": pilot["plan"]["validation_key"],
        })
        dispatch(parser().parse_args(["accept-pilot", str(self.run), "--reviewed", "Preview passed"]))
        request.extend(["--pilot-review", str(self.run / "pilot-review.json")])
        initial = self.profile.read_text()
        self.profile.write_text(initial.replace('s1_label = "species 1"', 's1_label = "changed"'))
        with self.assertRaisesRegex(ValueError, "does not match"):
            dispatch(parser().parse_args(request))
        self.profile.write_text(initial)
        manifest = dispatch(parser().parse_args(request))
        self.assertEqual(manifest["plan"]["stages"], ("palm", "render", "encode"))

    def test_render_existing_cli_reports_unsupported_input_then_plans_two_stages(self):
        data = self.root / "scalar.nc"
        with netCDF4.Dataset(data, "w") as dataset:
            for name in ("time", "zu", "y", "x"):
                dataset.createDimension(name, 2)
                dataset.createVariable(name, "f8", (name,))[:] = [0, 1]
            dataset.createVariable("kc_s1", "f4", ("time", "zu", "y", "x"))
        args = [*CLI, "render-existing", str(self.run), "--profile", str(self.profile),
                "--scalar", str(data), "--json"]
        failure = subprocess.run(args, capture_output=True, text=True, check=False)
        self.assertEqual(failure.returncode, 1, failure.stderr)
        self.assertIn("kc_s2", json.loads(failure.stdout)["message"])
        self.assertFalse(self.run.exists())
        with netCDF4.Dataset(data, "a") as dataset:
            dataset.createVariable("kc_s2", "f4", ("time", "zu", "y", "x"))
        result = json.loads(subprocess.check_output(args, text=True))
        self.assertEqual(result["plan"]["stages"], ["render", "encode"])

    def test_existing_render_audits_data_and_reuses_valid_frames_on_retry(self):
        data = self.root / "scalar.nc"
        with netCDF4.Dataset(data, "w") as dataset:
            for name in ("time", "zu", "y", "x"):
                dataset.createDimension(name, 2)
                dataset.createVariable(name, "f8", (name,))[:] = [0, 1]
            for name in ("kc_s1", "kc_s2"):
                scalar = dataset.createVariable(name, "f4", ("time", "zu", "y", "x"))
                scalar[:] = 0
                scalar[:, 0, :, :] = 0.1
        static = self.root / "static.nc"
        with netCDF4.Dataset(static, "w") as dataset:
            for name in ("x", "y", "zlad"):
                dataset.createDimension(name, 2)
                dataset.createVariable(name, "f8", (name,))[:] = [0, 1]
            dataset.createVariable("zt", "f4", ("y", "x"))[:] = 0
            dataset.createVariable("lad", "f4", ("zlad", "y", "x"))[:] = 0
        profile = self.profile.read_text()
        self.profile.write_text(re.sub(r'(?m)^static = ".*"$', f'static = "{static}"', profile))
        args = parser().parse_args(["render-existing", str(self.run), "--profile",
                                    str(self.profile), "--scalar", str(data)])
        payload = dispatch(args)["plan"]
        tmp = self.root / "node-local"
        tmp.mkdir()

        def fake_renderer(_modules, *argv):
            output = Path(argv[5])
            self.assertEqual(argv[-4:], ("--start", "0", "--stop", "2"))
            for index in range(2):
                frame = output / f"frame-{index:05d}"
                frame.with_suffix(".png").write_bytes(
                    b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + struct.pack(">II", 1920, 1080)
                    + b"\x00\x00\x00\x00IEND\xaeB`\x82"
                )
                published(frame.with_suffix(".json"), {"index": index, "time": float(index)})

        with patch.dict(os.environ, {"TMPDIR": str(tmp)}), patch(
                "pjk_animation.toolkit_artifacts.launch", side_effect=fake_renderer) as launch:
            render(self.run, payload, 1)
            render(self.run, payload, 2)
            launch.assert_called_once()
        audit = json.loads((self.run / "audit.json").read_text())
        self.assertEqual(audit["final"]["kc_s1"]["points_above_0.001"], 4)
        self.assertTrue((self.run / "frames-attempt-2/frame-00000.png").is_symlink())

    def test_encode_recovers_after_linking_movie_before_writing_receipt(self):
        self.run.mkdir()
        published(self.run / "frames.json", {"directory": str(self.run), "frames": 2})
        payload = {"site": {"encode_modules": ["ffmpeg"]}, "requests": {"encode": {"cpus": 1}}}
        movie = self.run / "animation.mp4"
        receipt = self.run / "movie.json"
        artifacts = "pjk_animation.toolkit_artifacts"

        def fake_encoder(_modules, *argv):
            Path(argv[-1]).write_bytes(b"encoded movie")

        movie.write_bytes(b"unrecognized movie")
        with self.assertRaises(FileExistsError):
            encode(self.run, payload, 1)
        self.assertFalse(receipt.exists())
        movie.unlink()

        with patch(f"{artifacts}.launch", side_effect=fake_encoder) as launch, patch(
                f"{artifacts}.subprocess.check_output", return_value="2"
        ), patch(f"{artifacts}.published", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                encode(self.run, payload, 1)
            launch.assert_called_once()
        self.assertTrue(movie.samefile(self.run / "animation-attempt-1.mp4"))
        self.assertFalse(receipt.exists())

        with patch(f"{artifacts}.launch") as launch:
            encode(self.run, payload, 2)
            launch.assert_not_called()
        self.assertEqual(json.loads(receipt.read_text()), {"movie": str(movie), "frames": 2})
        self.assertTrue(movie.samefile(self.run / "animation-attempt-1.mp4"))

    def test_verify_works_from_a_relocated_mount_without_loading_manifest(self):
        args = parser().parse_args(["verify", str(self.run)])
        with patch("pjk_animation.toolkit_artifacts.verify_movie",
                   return_value={"decode": "passed"}) as verify:
            result = dispatch(args)
        self.assertEqual(result, {"decode": "passed"})
        verify.assert_called_once_with(self.run.resolve())
        self.assertFalse((self.run / "plan.json").exists())

    def test_second_case_uses_its_own_grid_and_source_settings(self):
        self.parin.write_text(PARIN.replace("nx = 31", "nx = 15")
                              .replace("mask_x_loop(1,:) = 0.5, 30.5",
                                       "mask_x_loop(1,:) = 0.5, 14.5"))
        proposal = plan(self.profile, self.run, "pilot")
        self.assertIn("mask_x_loop(1,:) = 0.5, 14.5, 2.0", proposal["namelists"]["parin"])

    def test_resume_reconciles_job_accepted_before_disconnect(self):
        proposal = plan(self.profile, self.run, "pilot")
        self.run.mkdir()
        approval = digest(proposal)
        published(self.run / "plan.json", {"approval_id": approval, "plan": proposal})
        with patch(f"{MODULE}.site_preflight"), patch(f"{MODULE}.command",
                side_effect=subprocess.TimeoutExpired("sbatch", 60)):
            with self.assertRaises(subprocess.TimeoutExpired):
                submit(self.run, approval, False)
        ledger = json.loads((self.run / "jobs.json").read_text())
        self.assertIsNone(ledger["palm"][0]["job_id"])
        with patch(f"{MODULE}.site_preflight"), patch(f"{MODULE}.reconcile", return_value="10"), \
                patch(f"{MODULE}.scheduler_state", return_value="RUNNING"), \
                patch(f"{MODULE}.command", return_value="11") as slurm:
            result = submit(self.run, approval, True)
        self.assertEqual(result["palm"][0]["job_id"], "10")
        self.assertEqual(result["pilot_review"][0]["job_id"], "11")
        self.assertIn("--dependency=afterok:10", slurm.call_args.args)
        slurm.assert_called_once()

    def test_status_uses_accounting_after_completed_job_leaves_squeue(self):
        error = subprocess.CalledProcessError(1, ["squeue"])
        with patch(f"{MODULE}.command", side_effect=[error, "10|COMPLETED"]):
            self.assertEqual(scheduler_state("10"), "COMPLETED")

    def test_resume_rejects_ambiguous_submission_and_over_budget_retry(self):
        proposal = plan(self.profile, self.run, "pilot")
        proposal["limits"]["cpu_bu"] = proposal["compute_upper_bu"]
        self.run.mkdir()
        approval = digest(proposal)
        published(self.run / "plan.json", {"approval_id": approval, "plan": proposal})
        ledger = {"palm": [{"job_id": None, "name": "attempt", "started": "2026-01-01"}]}
        published(self.run / "jobs.json", ledger)
        with patch(f"{MODULE}.command", side_effect=["", ""]) as scheduler:
            with self.assertRaisesRegex(ValueError, "Ambiguous submission"):
                submit(self.run, approval, True)
            self.assertNotIn("sbatch", [call.args[0] for call in scheduler.call_args_list])
        ledger["palm"][0]["job_id"] = "10"
        published(self.run / "jobs.json", ledger)
        with patch(f"{MODULE}.scheduler_state", return_value="FAILED"):
            with self.assertRaisesRegex(ValueError, "CPU BU cap"):
                submit(self.run, approval, True)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_click_verify_decodes_a_real_movie_on_a_relocated_mount(self):
        self.run.mkdir()
        movie = self.run / "animation.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=1920x1080:r=24",
             "-frames:v", "2", "-threads", "1", "-c:v", "mpeg4", str(movie)],
            check=True,
        )
        published(self.run / "movie.json", {"movie": "/scratch/old/animation.mp4", "frames": 2})
        verified = json.loads(subprocess.check_output(
            [*CLI, "verify", str(self.run), "--json"], text=True
        ))
        self.assertEqual(verified["decode"], "passed")


if __name__ == "__main__":
    unittest.main()
