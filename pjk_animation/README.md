# PALM scalar animations on Roihu

Run the workflow from a PJK checkout; it does not depend on a separate
`aniwf` checkout or symlink. The active workflow was incorporated from
Jukka-Pekka Keskinen's `aniwf` revision `96b4bbd` under PJK's MIT license.

## Set up the case

Use the Roihu **CPU** login node to plan and submit, and keep the checkout
accessible to its compute nodes at the same path for the life of the run.
Load the profile's `site.control_module` (for example
`module load python-data/3.12-31.03`). The PJK CLI needs Python 3.11+ for
animation and PJK's normal Click, NumPy, xarray and SciPy dependencies.
Planning an existing scalar run and running compute stages also require
`netCDF4`. The launcher loads the reviewed control module; PALM MPI,
offscreen ParaView/VTK (`pvbatch`) and FFmpeg use separate module stacks
from the profile. Check availability on Roihu before approving a run.

Copy [`profiles/palm24-example.toml`](profiles/palm24-example.toml) to a
case-specific file. Set the project account, input paths, stage allocations
and limits, sampling envelope, native reference region and scene. The
template paths are placeholders; the requests are examples, not site
defaults. For a model run, use a CPU PALM 24.04 executable, a matching
precursor and static file, and namelists with `cyclic_fill`, serial
NetCDF-4 (`netcdf_data_format = 3`), no checkpoint output and a single
`kc_s1`/`kc_s2` output mask with explicit axis loops. Set `end_time` and
`dt_domask(1)` using the `@DURATION@` and `@INTERVAL@` placeholders; the
planner adds the native-resolution mask for pilots. Optional exact
namelist edits are included in the review diff. Do not copy case-specific
boundary conditions into unrelated cases.

Both species must share finite, increasing rectilinear axes and time, with
fields dimensioned `(time,z,y,x)` (PALM's actual coordinate names are
accepted). The static file must provide `zt`, `lad`, `x`, `y` and `zlad`;
the scalar `origin_z` must match the terrain datum. Set
`scene.static_xy_offset_metres` to align the static grid with the scalar
grid, e.g. `[1.5, 1.5]` for the original preset and `[0.0, 0.0]` if no
shift is needed. The render audit requires both species to be visible above
0.001 ppm at the final sample and rejects plumes reaching the output top
at a configured contour threshold. Sampled fields and simplified canopy
are visualization products, not quantitative research output.

## Plan, review and submit

Set `PROFILE` to your case profile and `PILOT` and `RUN` to **new**
absolute directories under `/scratch/<project_account>/`. Run from the
checkout (or use an absolute path to `pjk.py`):

```bash
python3 pjk.py animation plan "$PILOT" --profile "$PROFILE"
# Review plan.json before running the next command.
python3 pjk.py animation submit "$PILOT" --approve "$PILOT_APPROVAL_ID"
python3 pjk.py animation status "$PILOT" --json
# Inspect audit.json, the native-resolution comparison and the preview.
python3 pjk.py animation accept-pilot "$PILOT" --reviewed 'Describe what passed'
python3 pjk.py animation plan "$RUN" --profile "$PROFILE" --mode production \
  --pilot-review "$PILOT/pilot-review.json"
# Review this separately and use its own approval ID.
python3 pjk.py animation submit "$RUN" --approve "$PRODUCTION_APPROVAL_ID"
```

`plan` only writes review artifacts. Review the input paths, exact namelist
diff, stage dependencies, maximum CPU billing units (BU) and estimated
persistent storage. A run's absolute directory is its ID. Only `submit`
or `resume` with the exact ID printed as **Approval ID** can submit jobs.
Before submission the CLI checks reviewed file identities, current
project balance and conservative quota headroom, and uses `sbatch --test-only`
to check each job request. These are point-in-time checks, not reservations.
Use right-sized requests and the `test` partition for initial smoke runs.

Running jobs are scheduler-owned; closing SSH does not end the chain. If
submission was interrupted, use `status` and inspect `jobs.json` and the
Slurm logs before explicitly running `resume "$RUN" --approve "$PRODUCTION_APPROVAL_ID"`
under `python3 pjk.py animation`. Ambiguous job names and unknown accounting
records stop retries rather than risking duplicate submissions. All attempts
count toward budget caps; failed attempt data is retained. If the encoder
linked a validated MP4 but stopped before writing `movie.json`, a retry
restores the receipt without re-encoding. The renderer uses
node-local `$TMPDIR` for frame conversion and checks for free space before
launch. Do not run rendering, PALM or full verification on a login node.

## Render existing output or verify a movie

```bash
python3 pjk.py animation render-existing "$RERENDER" --profile "$PROFILE" \
  --scalar "$SCALAR"
# Review, then submit with the new approval ID.
python3 pjk.py animation submit "$RERENDER" --approve "$RENDER_APPROVAL_ID"

# On a local machine with FFmpeg and FFprobe:
python3 pjk.py animation verify /path/to/mounted/run --json
```

`render-existing` plans only rendering and encoding, with the same approval
requirement. `verify` uses the MP4 next to `movie.json`, even after the
directory is moved or mounted at a different path. It checks the 1080p,
24 fps stream and expected frame count, then decodes the complete movie.
It can also verify finished movies created by the original `aniwf` toolkit.
Keep any in-flight plans on the original toolkit: their approved manifest is
tied to its exact paths and file hashes. Do not edit those plans in place.
