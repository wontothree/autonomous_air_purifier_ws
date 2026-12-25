"""Verify the installed resources and archive layout independently of Git."""

from pathlib import Path
import tempfile
import unittest

from deploy import package
from namuhx_a1_gazebo.agent.nav2.navigation.config import PROFILES


class DistributionTest(unittest.TestCase):
    def test_manifest_has_required_files_and_no_local_outputs(self):
        files = package.MANIFEST.read_text().splitlines()
        self.assertEqual(files, sorted(set(files)))
        expected = {
            'small_house/a1', 'small_house/deploy/source-files.txt',
            'small_house/deploy/package.py', 'small_house/deploy/fetch_house.py',
            'small_house/README.md', 'small_house/THIRD_PARTY.md',
            'small_house/CMakeLists.txt', 'namuhx_a1_gazebo/nav2.py',
        }
        self.assertTrue(expected <= set(files))
        for name in files:
            path = Path(name)
            forbidden = {'dist', 'runs', '.build', '.venv', '.git', '__pycache__'}
            self.assertFalse(forbidden & set(path.parts))
            self.assertNotIn(path.suffix, {'.mp4', '.gif', '.so', '.log', '.pyc'})

    def test_release_contains_nav_profiles_and_static_viewer_files(self):
        files = set(package.MANIFEST.read_text().splitlines())
        for path in PROFILES:
            self.assertIn(path.relative_to(package.PACKAGE.parent).as_posix(), files)
        for folder, name in [('mission_board', 'mission'), ('viewer', 'viewer')]:
            for asset in ('index.html', f'{name}.js', f'{name}.css'):
                self.assertIn(f'namuhx_a1_gazebo/visualization/{folder}/{asset}', files)

    def test_release_contains_model_and_verified_world(self):
        paths = list(package.sources())
        files = dict(paths)
        self.assertEqual(len(files), len(paths))
        self.assertIn('small_house/namuhx-a1/urdf/a1.xacro', files)
        self.assertEqual(sum(name.endswith('.stl') for name in files), 5)
        self.assertIn('small_house/assets/small_house/worlds/small_house.world', files)
        self.assertTrue(all(path.is_file() for path in files.values()))

    def test_release_rejects_links_and_paths_outside_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'release'
            root.mkdir()
            outside = root.parent / 'local.py'
            outside.write_text('local')
            (root / 'link.py').symlink_to(outside)
            for path in ['../local.py', 'link.py', str(outside), 'missing.py']:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    package.checked_file(path, root)
