"""Exercise the transport layer with a temporary workspace, without model assets."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from build_cpu_bundle import build

PACKAGE = "interface_v1_20261230"


class RetryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.bundle = build(Path(tmp.name))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.pkg = self.work / PACKAGE
        self.env = dict(os.environ, INTERFACE_CPU_WORK_DIR=str(self.work))
        # Exit before calling any interpreter. Check exactly what the inner entrypoint received.
        (self.work / "activate.sh").write_text(
            'echo "ARGS=[$*] GPU=[$CUDA_VISIBLE_DEVICES] ID=[$INTERFACE_RUN_ID]"\nexit 0\n')
        (self.work / "site.yaml").touch()

    def invoke(self, *args, binary=None, rc=2):
        p = subprocess.run(["bash", str(binary or self.bundle), *args], cwd=self.work, env=self.env,
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(rc, p.returncode, p.stdout)
        self.assertFalse(list(self.work.glob(".interface_unpack.*")))
        return p.stdout

    def test_modes_and_repeat(self):
        first = self.invoke(rc=0)
        self.assertIn("ARGS=[--preflight] GPU=[] ID=[paper01]", first)
        inode = (self.pkg / "SHA256SUMS").stat().st_ino
        again = self.invoke("--na-only", rc=0)
        self.assertIn("ARGS=[--preflight --na-only] GPU=[] ID=[paper01]", again)
        self.assertEqual(inode, (self.pkg / "SHA256SUMS").stat().st_ino)
        self.assertEqual(2, len(list(self.work.glob("runs/interface_v1_paper01/cpu.*.log"))))

    def test_bad_flags(self):
        for args in (("--status",), ("--na-only", "--report"), ("",)):
            self.assertIn("用法", self.invoke(*args))
        self.assertFalse(self.pkg.exists())

    def test_missing_config(self):
        (self.work / "activate.sh").unlink()
        self.assertIn("activate.sh", self.invoke())
        self.assertFalse(self.pkg.exists())

    def test_corrupt_upload(self):
        broken = self.work / "broken.sh"
        for trim in (77, 153):
            broken.write_bytes(self.bundle.read_bytes()[:-trim])
            self.assertIn("重新上传", self.invoke(binary=broken))
            self.assertFalse(self.pkg.exists())

    def test_linked_destination(self):
        self.pkg.symlink_to(self.work)
        self.assertIn("拒绝", self.invoke())
        self.assertTrue(self.pkg.is_symlink())

    def test_partial_install(self):
        self.pkg.mkdir()
        keep = self.pkg / "old.txt"
        keep.write_text("preserved")
        self.assertIn("保留原件", self.invoke())
        self.assertEqual("preserved", keep.read_text())
        self.assertEqual([keep], list(self.pkg.iterdir()))

    def test_missing_upload_and_strict_parent(self):
        p = subprocess.run(["bash", "-ec", 'bash ./interface_v1_cpu.sh || echo "missing"; echo alive'],
                           cwd=self.work, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(0, p.returncode)
        self.assertIn("missing\nalive", p.stdout)


if __name__ == "__main__":
    unittest.main()
