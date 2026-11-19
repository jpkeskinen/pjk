"""Click entry points for the PALM animation workflow."""

from types import SimpleNamespace

import click


@click.group()
def animation():
    """Plan, run and verify PALM scalar animations."""


def _workflow_command(action, description, *options):
    def run(run, **values):
        from .animation_cli import run_action

        status = run_action(SimpleNamespace(action=action, run=run, **values))
        if status:
            raise click.exceptions.Exit(status)

    run = click.argument("run", type=click.Path(path_type=str))(run)
    run = click.option("--json", is_flag=True, help="Emit versioned JSON.")(run)
    for declarations, settings in options:
        run = click.option(*declarations, **settings)(run)
    animation.command(action, help=description)(run)


PROFILE = (("--profile",), {"required": True, "help": "Case profile TOML."})
APPROVAL = (("--approve",), {"required": True, "help": "Exact reviewed approval ID."})

_workflow_command(
    "plan", "Create a pilot or production plan without submitting jobs.", PROFILE,
    (("--mode",), {"type": click.Choice(["pilot", "production"]), "default": "pilot",
                  "show_default": True}),
    (("--pilot-review",), {"help": "Accepted pilot review for production."}),
)
_workflow_command(
    "render-existing", "Plan render and encode jobs for an existing scalar file.", PROFILE,
    (("--scalar",), {"required": True, "help": "Existing PALM scalar NetCDF file."}),
)
_workflow_command("submit", "Submit a reviewed plan on Roihu CPU.", APPROVAL)
_workflow_command("resume", "Reconcile and resume an approved run.", APPROVAL)
_workflow_command("status", "Report the recorded Slurm jobs and their states.")
_workflow_command("verify", "Probe and decode a completed movie locally.")
_workflow_command(
    "accept-pilot", "Record human acceptance of a passed pilot.",
    (("--reviewed",), {"required": True, "help": "Notes on the reviewed preview and audit."}),
)
