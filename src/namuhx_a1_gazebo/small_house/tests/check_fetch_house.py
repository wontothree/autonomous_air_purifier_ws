"""Small House provisioning checks. No network or ROS graph required."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deploy import fetch_house


def segment(marker, payload):
    return bytes([255, marker]) + (len(payload) + 2).to_bytes(2, 'big') + payload


class HouseInstallation(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / 'small_house.sha256'
        self.destination = self.root / 'small_house'
        self.manifest.write_text('# ' + 'a' * 40 + '\n' + sha256(b'one').hexdigest()
                                 + '  LICENSE\n' + sha256(b'two').hexdigest()
                                 + '  maps/map with spaces.yaml\n')

    def test_no_partial_install_or_overwrite(self):
        (self.root / 'LICENSE').write_bytes(b'one')
        (self.root / 'maps').mkdir()
        sample = self.root / 'maps/map with spaces.yaml'
        sample.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            fetch_house.provision(self.destination, self.root, self.manifest)
        self.assertFalse(self.destination.exists())
        sample.write_bytes(b'two')
        self.assertEqual(fetch_house.provision(self.destination, self.root, self.manifest), 2)
        with patch.object(fetch_house, 'download', side_effect=AssertionError):
            self.assertEqual(fetch_house.provision(self.destination, manifest=self.manifest), 2)
        installed = self.destination / 'LICENSE'
        installed.write_bytes(b'local')
        with self.assertRaisesRegex(ValueError, 'Existing asset'):
            fetch_house.provision(self.destination, self.root, self.manifest)
        self.assertEqual(installed.read_bytes(), b'local')

    def test_jpeg_keeps_colour_profile_and_scan_bytes(self):
        prefix = b'\xff\xd8' + segment(0xe2, b'ICC_PROFILE')
        metadata = (segment(0xe1, b'Exif\x00\x00') + segment(0xed, b'Photoshop')
                    + segment(0xe1, b'http://ns.adobe.com/xap/1.0/'))
        scan = b'\xff\xda\x00\x02\xaa\xbb\xff\x00\xff\xd9'
        self.assertEqual(fetch_house.strip_photo_metadata(prefix + metadata + scan), prefix + scan)

    def test_invalid_manifest_path_never_downloads(self):
        self.manifest.write_text('# ' + 'a' * 40 + '\n' + '0' * 64 + '  ../bad\n')
        with patch.object(fetch_house, 'download', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'Invalid Small House entry'):
                fetch_house.provision(self.destination, manifest=self.manifest)
