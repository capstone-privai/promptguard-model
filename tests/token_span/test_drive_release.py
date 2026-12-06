"""token_span.drive.release: permanent deletion of an old checkpoint on Drive, with fakes for the API and the quota."""
from pathlib import Path

from privai_model.token_span import drive


class FakeDrive:
    def __init__(self, fail=False):
        self.deleted, self.fail = [], fail

    def files(self):
        return self

    def delete(self, fileId):
        self.fid = fileId
        return self

    def execute(self):
        if self.fail:
            raise RuntimeError('quota')
        self.deleted.append(self.fid)


def folder(tmp_path, name='last', size=1000):
    d = tmp_path / name
    d.mkdir()
    (d / 'checkpoint.pt').write_bytes(b'x' * size)
    return d


def test_release_renames_deletes_by_id_and_waits_for_the_room(tmp_path):
    d, api, frees = folder(tmp_path), FakeDrive(), [100, 100, 100, 1200]  # the quota catches up on the 4th look
    logs = []
    free = lambda p: frees.pop(0) if len(frees) > 1 else frees[0]
    assert drive.release(d, wait=5, poll=0, service=api, id_of=lambda p: 'ID-' + p.name, free=free, log=logs.append)
    assert api.deleted == ['ID-last']
    assert not d.exists() and [p.name.startswith('last.released-') for p in tmp_path.iterdir()] == [True]
    assert '"room_back": true' in logs[-1]


def test_a_failed_delete_puts_the_folder_back(tmp_path):
    d = folder(tmp_path)
    assert not drive.release(d, service=FakeDrive(fail=True), id_of=lambda p: 'ID', free=lambda p: 0, log=lambda m: None)
    assert (d / 'checkpoint.pt').exists() and [p.name for p in tmp_path.iterdir()] == ['last']


def test_without_a_drive_id_nothing_is_touched(tmp_path):
    d = folder(tmp_path)

    def no_id(path):
        raise OSError('no xattr')

    assert not drive.release(d, service=FakeDrive(), id_of=no_id, log=lambda m: None)
    assert (d / 'checkpoint.pt').exists()


def test_a_missing_folder_counts_as_released(tmp_path):
    assert drive.release(tmp_path / 'best', service=FakeDrive(), log=lambda m: None)


def test_the_colab_run_enables_release_and_uses_it_for_the_final_cleanup():
    text = (Path(__file__).resolve().parents[2] / 'scripts/colab_token_span.sh').read_text()
    assert '--set drive_release=true' in text
    assert 'python -m privai_model.token_span.drive release "$OUT/last" || rm -rf "$OUT/last"' in text
