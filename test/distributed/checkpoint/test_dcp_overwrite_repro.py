"""Regression test: a crash during an in-place overwrite must not load a mix of two saves.

Save OLD into a directory, then save NEW into the same directory with the
metadata swap (FileSystemWriter.finish) failing, simulating a crash.
A load must either raise, or return the OLD values. Returning NEW values
under the OLD metadata (or any mix) is silent corruption.

Marked xfail(strict=True): it fails on torch 2.15.0 and should start
passing (XPASS -> failure) once a fix lands, which is the signal to
remove the marker.
"""
import os
import shutil
import tempfile
from unittest import mock

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystemWriter

OLD, NEW = 10.0, 11.0


def _state(base):
    # distinct value per element so a mixed load cannot pass by accident
    return {"w": torch.arange(8, dtype=torch.float32) + base}


@pytest.mark.xfail(strict=True, reason="in-place overwrite is not crash-safe (silent mixed load)")
def test_crash_during_overwrite_does_not_load_new_values_silently():
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "ckpt")
        dcp.save(_state(OLD), storage_writer=FileSystemWriter(path), no_dist=True)

        crash = RuntimeError("simulated crash before metadata swap")
        with mock.patch.object(FileSystemWriter, "finish", side_effect=crash):
            with pytest.raises(BaseException):  # CheckpointException derives from BaseException
                dcp.save(_state(NEW), storage_writer=FileSystemWriter(path), no_dist=True)

        target = {"w": torch.zeros(8)}
        try:
            dcp.load(target, checkpoint_id=path, no_dist=True)
        except Exception:
            return  # loud failure is acceptable

        loaded = target["w"]
        assert torch.equal(loaded, _state(OLD)["w"]), (
            f"silent load after crash: got {loaded.tolist()}, expected OLD {_state(OLD)['w'].tolist()}"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
