"""Free room on Google Drive for a checkpoint swap during Colab training.

On the Colab Drive mount a removed file goes to the Drive trash and keeps counting against the quota for 30 days, so
replacing the ~3.7 GB mmBERT-base checkpoint each epoch needs room for two copies, and after a few epochs for many.
`release` deletes a folder permanently through the Drive API instead: the folder is first renamed (so its name is
free at once, even while the mount still lists the deleted copy), then deleted by its Drive ID, and the call waits
until the mount reports the freed room (the quota lags the deletion by about a minute).

It needs Drive API credentials in the process: on Colab, run `google.colab.auth.authenticate_user()` in the notebook
before starting the training process (the credentials reach child processes through the environment). Without them,
or off Drive, `release` deletes nothing and returns False, and the trainer keeps the old copy as before.

  python -m privai_model.token_span.drive release PATH     # the same from a shell; exit 1 if PATH was not released
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

DRIVE_SCOPE = 'https://www.googleapis.com/auth/drive'
_service = None


def drive_service():
    global _service
    if _service is None:
        import google.auth
        from googleapiclient.discovery import build
        credentials, _ = google.auth.default(scopes=[DRIVE_SCOPE])
        _service = build('drive', 'v3', credentials=credentials, cache_discovery=False)
    return _service


def drive_id(path):
    """The Drive file ID the Colab mount exposes for `path` (extended attribute user.drive.id)."""
    return os.getxattr(path, 'user.drive.id').decode()


def tree_size(path):
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def free_bytes(path):
    return shutil.disk_usage(path).free


def release(directory, wait=600, poll=15, service=None, id_of=drive_id, free=free_bytes, log=print):
    """Permanently delete `directory` (a folder on the Drive mount) and wait for the room it held. Returns True when
    it is gone (or was not there), False when it could not be deleted (then it is left as it was)."""
    directory = Path(directory)
    if not directory.exists():
        return True
    parent = directory.parent
    try:
        fid = id_of(directory)
    except OSError as e:
        log(json.dumps(dict(event='drive_release_skipped', path=str(directory), reason=f'no Drive ID: {e}')))
        return False
    try:
        svc = service or drive_service()
    except Exception as e:  # no google-auth / no credentials: keep the old copy
        log(json.dumps(dict(event='drive_release_skipped', path=str(directory), reason=f'no Drive API: {type(e).__name__}')))
        return False
    size, before = tree_size(directory), free(parent)
    gone = directory.with_name(f'{directory.name}.released-{int(time.time())}')
    directory.rename(gone)
    try:
        svc.files().delete(fileId=fid).execute()  # permanent: a deleted (not trashed) file leaves the quota
    except Exception as e:
        gone.rename(directory)
        log(json.dumps(dict(event='drive_release_failed', path=str(directory), reason=type(e).__name__)))
        return False
    deadline = time.monotonic() + wait
    while free(parent) < before + 0.9 * size and time.monotonic() < deadline:
        time.sleep(poll)
    log(json.dumps(dict(event='drive_released', path=str(directory), mb=size // 10**6,
                        room_back=free(parent) >= before + 0.9 * size)))
    return True


def main(argv):
    if len(argv) != 2 or argv[0] != 'release':
        sys.exit('usage: python -m privai_model.token_span.drive release PATH')
    sys.exit(0 if release(argv[1]) else 1)


if __name__ == '__main__':
    main(sys.argv[1:])
