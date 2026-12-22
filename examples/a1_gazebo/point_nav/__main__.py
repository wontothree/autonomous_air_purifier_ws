"""Run the A1 Gazebo GUI and the click-to-navigate controller together."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from .control import Controller
from .world import make_world


def main():
    with tempfile.TemporaryDirectory(prefix='a1-world-') as directory:
        world = make_world(Path(directory))
        config = Path(__file__).with_name('gui.config')
        # Create Gazebo as its own process group before starting transport threads.
        sim = subprocess.Popen(['gz', 'sim', '-r', '--gui-config', str(config), str(world)],
                               start_new_session=True)
        control = None
        try:
            control = Controller()
            while sim.poll() is None:
                control.update()
                time.sleep(.04)
            return sim.returncode
        except KeyboardInterrupt:
            return 0
        finally:
            if control:
                control.close()
            if sim.poll() is None:
                os.killpg(sim.pid, signal.SIGINT)
                try:
                    sim.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(sim.pid, signal.SIGKILL)
                    sim.wait()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
