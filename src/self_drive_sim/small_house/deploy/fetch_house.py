"""Install the pinned Small House export without copying an entire upstream repository."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import sleep
from urllib.parse import quote
from urllib.request import urlopen


ASSETS = Path(__file__).resolve().parents[1] / 'assets'
UPSTREAM = ('https://raw.githubusercontent.com/EasyNavigation/easynav_playgrounds/'
            '{revision}/playground_kobuki/easynav_playground_kobuki_worlds/')


def read_manifest(path):
    header, *lines = path.read_text(encoding='utf-8').splitlines()
    if not re.fullmatch('# [0-9a-f]{40}', header) or not lines:
        raise ValueError('Invalid Small House manifest')
    files = {}
    for line in lines:
        digest, name = line.split('  ', 1)
        relative = Path(name)
        if (not re.fullmatch('[0-9a-f]{64}', digest) or relative.is_absolute()
                or not relative.parts or '..' in relative.parts or relative in files):
            raise ValueError(f'Invalid Small House entry: {name}')
        files[relative] = digest
    return header[2:], files


def strip_photo_metadata(data):
    """Drop EXIF, XMP and Photoshop headers, preserving ICC and compressed scan bytes."""
    if not data.startswith(b'\xff\xd8'):
        raise ValueError('Missing JPEG signature')
    offset = 2
    result = bytearray(data[:offset])
    while data[offset:offset + 1] == b'\xff':
        marker = data[offset + 1:offset + 2]
        if marker == b'\xda':  # Start of scan
            return bytes(result) + data[offset:]
        size = int.from_bytes(data[offset + 2:offset + 4], 'big')
        end = offset + 2 + size
        if size < 2 or end > len(data):
            break
        drop = (marker == b'\xed' or
                (marker == b'\xe1' and data.startswith((b'Exif\x00\x00', b'http://ns.adobe.com/'),
                                                       offset + 4)))
        if not drop:
            result.extend(data[offset:end])
        offset = end
    raise ValueError('Malformed Small House JPEG header')


def download(revision, relative):
    url = UPSTREAM.format(revision=revision) + quote(relative.as_posix())
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read(8 * 1024 * 1024)  # Largest pinned file is 6.4 MiB.
        except OSError as error:
            if attempt == 2:
                raise OSError(f'Cannot download {relative}: {error}') from error
            sleep(2 ** attempt)


def provision(destination, source=None, manifest=ASSETS / 'small_house.sha256'):
    """Publish the directory in one rename only after every file is verified."""
    revision, files = read_manifest(manifest)
    if destination.is_symlink():
        raise ValueError(f'Refusing a symlink destination: {destination}')
    if destination.exists() and any(destination.iterdir()):
        for relative, digest in files.items():
            if sha256((destination / relative).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Existing asset differs: {relative}. Choose a new destination.')
        return len(files)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix='.house-') as temp:
        stage = Path(temp) / 'small_house'

        def install(relative):
            data = (source / relative).read_bytes() if source else download(revision, relative)
            if relative.suffix == '.jpg' and sha256(data).hexdigest() != files[relative]:
                data = strip_photo_metadata(data)
            if sha256(data).hexdigest() != files[relative]:
                raise ValueError(f'SHA-256 mismatch: {relative}')
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        with ThreadPoolExecutor(max_workers=8) as pool:
            for count, _ in enumerate(pool.map(install, files), 1):
                if count % 50 == 0:
                    print(f'Verified {count}/{len(files)} Small House files', flush=True)
        stage.rename(destination)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Local Small House directory (offline)')
    parser.add_argument('--destination', type=Path,
                        default=Path(os.environ.get('A1_HOUSE_DIR') or ASSETS / 'small_house'),
                        help='Defaults to A1_HOUSE_DIR, then assets/small_house')
    args = parser.parse_args()
    try:
        count = provision(args.destination, args.source)
    except (ValueError, OSError) as error:
        parser.exit(1, f'Small House: {error}\n')
    print(f'Small House ready: {count} verified files in {args.destination}')


if __name__ == '__main__':
    main()
