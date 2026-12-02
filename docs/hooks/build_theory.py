"""Build the theory PDF and let MkDocs copy it into the site."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File


def on_files(files, config):
    source = Path(config.docs_dir) / "theory" / "fdtd.tex"
    with TemporaryDirectory(prefix="fdtd-theory-") as output:
        try:
            subprocess.run(
                ["tectonic", "--outdir", output, str(source)],
                check=True,
            )
        except FileNotFoundError as error:
            raise PluginError("Install Tectonic to build the theory PDF.") from error
        except subprocess.CalledProcessError as error:
            raise PluginError("Tectonic failed to build the theory PDF.") from error
        files.append(
            File.generated(
                config,
                "theory/fdtd.pdf",
                content=(Path(output) / "fdtd.pdf").read_bytes(),
            )
        )
    return files
