"""Hardware and storage gates for the paired benchmark."""
import plistlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import machine


class HardwareGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.pack = Path(self.temp.name) / 'pack'
        self.state = Path(self.temp.name) / 'state'
        self.pack.mkdir()
        self.state.mkdir()
        self.cpu = 'Apple M1 Max'
        self.ram = str(64 * 1024 ** 3)
        self.battery = 'Now drawing from \'AC Power\''
        self.pack_disk = {'Internal': True, 'SolidState': True, 'BusProtocol': 'Apple Fabric'}
        self.scratch_disk = dict(self.pack_disk)
        self.df_missing = False
        self.disk_error = False
        self.invalid_plist = False

    def read(self, *args):
        if args[:2] == ('/bin/df', '-P'):
            if self.df_missing:
                return None
            device = '/dev/pack' if args[2] == str(self.pack.resolve()) else '/dev/scratch'
            return f'Filesystem 1024-blocks Used Available Capacity Mounted on\n{device} 20 10 10 50% /'
        if args == ('/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'):
            return self.cpu
        if args == ('/usr/sbin/sysctl', '-n', 'hw.memsize'):
            return self.ram
        if args == ('/usr/bin/pmset', '-g', 'batt'):
            return self.battery
        return 'recorded'

    def diskutil(self, args, *, timeout):
        if self.disk_error:
            raise subprocess.CalledProcessError(1, args)
        if self.invalid_plist:
            return b'<?xml version="1.0"?><plist>'
        disk = self.pack_disk if args[-1] == '/dev/pack' else self.scratch_disk
        return plistlib.dumps(disk)

    def check(self):
        with patch.object(machine, 'read', side_effect=self.read), \
                patch.object(machine.subprocess, 'check_output', side_effect=self.diskutil):
            return machine.require_benchmark_hardware(self.pack, self.state)

    def test_eligible_machine_records_both_volumes(self):
        result = self.check()
        self.assertEqual(result['ram'], self.ram)
        self.assertEqual(result['storage'], self.pack_disk)
        self.assertEqual(result['scratch_storage'], self.scratch_disk)
        self.assertTrue(result['state']['ac'])

    def test_cpu_and_memory_requirements(self):
        for cpu, ram in (('Apple M2 Max', self.ram), ('Apple M1 Max', str(32 * 1024 ** 3)),
                         ('Apple M1 Max', None), ('Apple M1 Max', 'invalid')):
            with self.subTest(cpu=cpu, ram=ram):
                self.cpu, self.ram = cpu, ram
                with self.assertRaisesRegex(RuntimeError, 'benchmark'):
                    self.check()

    def test_requires_ac(self):
        for battery in ('Now drawing from \'Battery Power\'', None):
            with self.subTest(battery=battery):
                self.battery = battery
                with self.assertRaisesRegex(RuntimeError, 'AC power'):
                    self.check()

    def test_requires_internal_ssd_for_both_volumes(self):
        for label in ('pack_disk', 'scratch_disk'):
            for property_name, value in (('Internal', False), ('SolidState', False),
                                         ('Internal', None), ('SolidState', None),
                                         ('Internal', 1)):
                with self.subTest(volume=label, property=property_name, value=value):
                    self.pack_disk = {'Internal': True, 'SolidState': True}
                    self.scratch_disk = {'Internal': True, 'SolidState': True}
                    if value is None:
                        del getattr(self, label)[property_name]
                    else:
                        getattr(self, label)[property_name] = value
                    with self.assertRaisesRegex(RuntimeError, 'internal SSD'):
                        self.check()

    def test_fails_closed_if_storage_cannot_be_read(self):
        self.df_missing = True
        with self.assertRaisesRegex(RuntimeError, 'identify storage'):
            self.check()
        self.df_missing = False
        self.disk_error = True
        with self.assertRaisesRegex(RuntimeError, 'verify benchmark hardware'):
            self.check()
        self.disk_error = False
        self.invalid_plist = True
        with self.assertRaisesRegex(RuntimeError, 'verify benchmark hardware'):
            self.check()
        self.invalid_plist = False
        self.state.rmdir()
        with self.assertRaisesRegex(RuntimeError, 'verify benchmark hardware'):
            self.check()


if __name__ == '__main__':
    unittest.main()
