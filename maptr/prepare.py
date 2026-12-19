"""Create a MapTR checkout with the UATP implementation."""

import argparse
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

UPSTREAM_REVISION = '0a11ee4b925e4967f2f889079d4086b663d396dc'
FILES = Path(__file__).resolve().parent / 'files'


def prepare(base, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.uatp-', dir=destination.parent) as temporary:
        staging = Path(temporary)
        export = staging / 'maptr.tar'
        subprocess.run(
            ['git', '-C', str(base), 'archive', '--format=tar', f'--output={export}',
             UPSTREAM_REVISION, 'MapTR_modified'],
            check=True,
        )
        with tarfile.open(export) as archive:
            for member in archive.getmembers():
                path = Path(member.name)
                if path.is_absolute() or '..' in path.parts or path.parts[0] != 'MapTR_modified':
                    raise ValueError(f'Unexpected path in the MapTR archive: {member.name}')
                if not member.isfile() and not member.isdir():
                    raise ValueError(f'Unexpected item in the MapTR archive: {member.name}')
            archive.extractall(staging)

        maptr = staging / 'MapTR_modified'
        for source in FILES.rglob('*'):
            if source.is_file():
                target = maptr / source.relative_to(FILES)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        maptr.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream_checkout', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    prepare(args.upstream_checkout.resolve(), args.destination.absolute())
