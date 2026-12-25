"""Build a deterministic portable archive from installed or source resources."""

import gzip
import hashlib
import os
from pathlib import Path
import tarfile
import tempfile

from namuhx_a1_gazebo.simulation.small_house.config import HOUSE, PACKAGE, robot_directory, STATE

ROOT = Path(__file__).resolve().parents[1]
NAME = 'a1-small-house-amcl'
MANIFEST = ROOT / 'deploy/source-files.txt'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_file(name, root):
    relative = Path(name)
    path = root / relative
    if (relative.is_absolute() or '..' in relative.parts or path.resolve() != path
            or not path.is_file()):
        raise ValueError(f'Expected a regular file in the source tree: {name}')
    return path


def sources():
    # Package only the allowlisted module files and support resources.
    roots = {'small_house': ROOT, 'namuhx_a1_gazebo': PACKAGE}
    for name in MANIFEST.read_text(encoding='utf-8').splitlines():
        prefix, relative = name.split('/', 1)
        yield name, checked_file(relative, roots[prefix])

    # Reuse the workspace model. Only the portable archive needs its own copy.
    model = robot_directory()
    meshes = ('base', 'face', 'grill', 'head', 'neck')
    for name in ['urdf/a1.xacro', *(f'meshes/{m}.stl' for m in meshes)]:
        yield f'small_house/namuhx-a1/{name}', (model / name).resolve(strict=True)

    for line in (ROOT / 'assets/small_house.sha256').read_text().splitlines()[1:]:
        expected, relative = line.split('  ', 1)
        path = checked_file(relative, HOUSE.resolve())
        if digest(path) != expected:
            raise ValueError(f'House asset differs from manifest: {relative}')
        yield f'small_house/assets/small_house/{relative}', path


def main():
    dist = STATE / 'dist'
    dist.mkdir(parents=True, exist_ok=True)
    target = dist / f'{NAME}.tar.gz'
    paths = sorted(sources())
    if len({name for name, _ in paths}) != len(paths):
        raise ValueError('Duplicate source path in the distribution manifests')
    with tempfile.TemporaryDirectory(dir=dist) as temp:
        out = Path(temp) / target.name
        with (
            out.open('wb') as raw,
            gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz,
            tarfile.open(fileobj=gz, mode='w|') as tar,
        ):
            for name, path in paths:
                member = tarfile.TarInfo(f'{NAME}/{name}')
                member.size = path.stat().st_size
                member.mode = 0o755 if name == 'small_house/a1' else 0o644
                with path.open('rb') as source:
                    tar.addfile(member, source)
        archive_hash = digest(out)
        checksum = Path(temp) / f'{target.name}.sha256'
        checksum.write_text(f'{archive_hash}  {target.name}\n')
        os.replace(out, target)
        os.replace(checksum, dist / checksum.name)
    print(f'{target} · {len(paths)} files · sha256 {archive_hash}')


if __name__ == '__main__':
    main()
