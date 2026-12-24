"""CPU regression with prepared Clean frames: python -B server_scripts/d1/test_augment.py [root]."""
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from patch_materials import instrument_materials

KIT = Path(__file__).resolve().parents[2] / "vlm_wam_50task_kit"


def check(root, tmp):
    # Compare the staged renderer and the untouched V3 implementation in one process.
    for name in ("data_tools", "original"):
        dest = tmp / name
        dest.mkdir()
        for file in ("__init__.py", "frames.py", "materials.py"):
            shutil.copyfile(KIT/"data_tools"/file, dest/file)
    materials = tmp/"data_tools/materials.py"
    materials.write_text(instrument_materials(materials.read_text()))
    sys.path.insert(0, str(tmp))
    from augment import build_bank, load_d1_sample
    from data_tools.frames import load_sample, records, scene_for
    from original.frames import load_sample as reference

    cv2.setNumThreads(1)
    rows = records(root)
    bank = tmp/"bank.npz"
    metadata = build_bank(root, bank)
    build_bank(root, tmp/"repeat.npz")
    assert bank.read_bytes() == (tmp/"repeat.npz").read_bytes()
    active = {m["key"]: m for m in metadata["items"] if not m["reserved"]}
    bg = tmp/"textures"
    bg.mkdir()
    Image.new("RGB", (300, 300), (240, 20, 110)).save(bg/"test.png")
    rng = np.random.default_rng(23)
    expected = np.random.get_state()
    for i, index in enumerate(rng.permutation(len(rows))[:24]):
        row = rows[index]
        variant, slot, epoch = i % 3 + 1, 4*i + 3, i % 6
        background = bg if i % 2 else None
        base = load_sample(root, row, variant, background, "v3", epoch)
        ref = reference(root, row, variant, background, "v3", epoch)
        args = (variant, background, epoch, slot, bank)
        result = load_d1_sample(root, row, *args)
        scene_for.cache_clear()
        replay = load_d1_sample(root, row, *args)
        for key, value in ref.items():
            assert np.array_equal(value, base[key]), key
            assert np.array_equal(result[key], replay[key]), key
            if key != "views":
                assert np.array_equal(value, result[key]), key
        assert result["d1_sources"] == replay["d1_sources"]
        for m in result["d1_sources"]:
            assert active[m["key"]]["task"] == m["task"] != row["task"]
        with np.load(root/row["file"], allow_pickle=False) as frame:
            changed = np.any(result["views"] != ref["views"], axis=-1)
            assert not np.any(changed & (frame["labels"] >= 3))
            assert bool(changed.any()) == bool(result["d1_count"])
        blocked = dict(row, instruction="Bottle, can, basket, laptop.")
        fallback = load_d1_sample(root, blocked, *args)
        assert fallback["d1_count"] == 0 and np.array_equal(fallback["views"], ref["views"])
    assert all(np.array_equal(x, y) for x, y in zip(expected, np.random.get_state()))
    for bad_row, bad_slot in ((rows[0], 0), (records(root, "holdout")[0], 3)):
        try:
            load_d1_sample(root, bad_row, 1, None, 0, bad_slot, bank)
        except ValueError:
            continue
        raise AssertionError("Accepted a holdout frame or an invalid slot")
    print("D1 renderer parity, replay, foreground, split and fallback checks passed", metadata["counts"])


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(sys.argv[1]) if len(sys.argv) > 1 else KIT/"data_prepared", Path(folder))
