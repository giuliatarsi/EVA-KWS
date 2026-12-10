"""Restore original repository-relative paths from EVA's deduplicated ZIP."""
import argparse
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
import shutil
import zipfile


def safe_relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or '\\' in value or not path.parts:
        raise ValueError(f'Unsafe archive path: {value!r}')
    return Path(*path.parts)


def restore(archive, destination):
    destination = destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Destination must be empty; existing project files are never overwritten.')
    with zipfile.ZipFile(archive) as z:
        indexes = [n for n in z.namelist() if n.endswith('/FILE_INDEX.csv')]
        if len(indexes) != 1:
            raise ValueError('Expected exactly one FILE_INDEX.csv.')
        prefix = indexes[0].removesuffix('FILE_INDEX.csv')
        rows = list(csv.DictReader(io.StringIO(z.read(indexes[0]).decode('utf-8'))))
        checked = {}
        for row in rows:
            safe_relative(row['source'])
            member = prefix + safe_relative(row['archive_path']).as_posix()
            if member not in checked:
                data = z.read(member)
                checked[member] = (len(data), hashlib.sha256(data).hexdigest())
            if checked[member] != (int(row['bytes']), row['sha256']):
                raise ValueError(f'Checksum/size mismatch: {member}')
        destination.mkdir(parents=True, exist_ok=True)
        for row in rows:
            target = destination / safe_relative(row['source'])
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(prefix + safe_relative(row['archive_path']).as_posix()) as source:
                with target.open('xb') as output:
                    shutil.copyfileobj(source, output)
        print(f'Restored {len(rows)} indexed files to {destination}')
        print('Manual annotations and package README remain in the ZIP under their documented paths.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path(__file__).resolve().parents[1] / 'EVA_experimental_data_v1.zip')
    parser.add_argument('--destination', type=Path, required=True, help='New or empty destination; never the working repository.')
    args = parser.parse_args()
    restore(args.archive, args.destination)


if __name__ == '__main__':
    main()
