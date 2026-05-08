"""
tests/test_loaders.py
──────────────────────
Tests for MineLib data loaders.
"""

import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import generate_toy_instance
from src.models.block_model import Block, BlockModel


class TestBlockModelSerialization:
    def test_save_and_load_json(self, tmp_path):
        model = generate_toy_instance(nx=3, ny=3, nz=2)
        path = str(tmp_path / "test_model.json")
        model.save(path)
        loaded = BlockModel.load(path)
        assert loaded.n_blocks == model.n_blocks
        assert loaded.n_precedences == model.n_precedences
        assert loaded.name == model.name

    def test_block_values_preserved(self, tmp_path):
        model = generate_toy_instance(nx=3, ny=3, nz=2, seed=7)
        path = str(tmp_path / "model.json")
        model.save(path)
        loaded = BlockModel.load(path)
        for bid in model.blocks:
            assert abs(loaded.blocks[bid].value - model.blocks[bid].value) < 1e-9

    def test_predecessors_preserved(self, tmp_path):
        model = generate_toy_instance(nx=3, ny=3, nz=2)
        path = str(tmp_path / "model.json")
        model.save(path)
        loaded = BlockModel.load(path)
        for bid in model.blocks:
            orig_preds = sorted(model.blocks[bid].predecessors)
            load_preds = sorted(loaded.blocks[bid].predecessors)
            assert orig_preds == load_preds


class TestUPITFileParser:
    def test_parse_synthetic_file(self, tmp_path):
        """Create a minimal .upit file and verify parsing."""
        from src.loaders import UPITLoader

        content = """5 4
0 10.0 0 0 0
1 -5.0 1 0 0
2  8.0 0 1 0
3 -3.0 0 0 1
4  6.0 1 0 1
0 3
1 3
0 4
1 4
"""
        upit_file = tmp_path / "test.upit"
        upit_file.write_text(content)

        instance = UPITLoader(str(upit_file)).load()
        assert instance.n_blocks == 5
        assert instance.n_precedences == 4
        assert instance.block_model.blocks[0].value == 10.0
        assert instance.block_model.blocks[1].value == -5.0

    def test_file_not_found_raises(self):
        from src.loaders import UPITLoader
        with pytest.raises(FileNotFoundError):
            UPITLoader("nonexistent_file.upit").load()
