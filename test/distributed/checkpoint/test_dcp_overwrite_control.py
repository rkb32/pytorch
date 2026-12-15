# Control: same steps as the PR's test_interrupted_overwrite, but as standalone pytest.
import tempfile
from pathlib import Path
from unittest import mock

import torch
from torch.distributed.checkpoint import load, save
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.filesystem import FileSystemWriter


def test_pr_scenario_control():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        first = {"weight": torch.tensor([1])}
        second = {"weight": torch.tensor([2])}
        writer = FileSystemWriter(path)
        save(first, storage_writer=writer, no_dist=True)
        with mock.patch.object(writer, "finish", side_effect=OSError("interrupted")):
            try:
                save(second, storage_writer=writer, no_dist=True)
            except BaseException:
                pass
        restored = {"weight": torch.empty_like(first["weight"])}
        load(restored, checkpoint_id=path, no_dist=True)
        assert torch.equal(restored["weight"], first["weight"]), restored["weight"].tolist()
