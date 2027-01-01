import os
from pathlib import Path
import subprocess
import socket
import tempfile
import sys
import unittest
from sandbox import profile, command


@unittest.skipUnless(Path('/usr/bin/sandbox-exec').exists(), 'macOS sandbox required')
class Isolation(unittest.TestCase):
    def test_restricts_untrusted_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work, secret = root / 'work', root / 'hidden'
            work.mkdir()
            secret.mkdir()
            (secret / 'secret').write_text('private')
            rules = root / 'profile'
            rules.write_text(profile(work, [work], [work]))
            proc = subprocess.run(command(rules, '/bin/cat', [str(secret / 'secret')]),
                                  capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn(b'private', proc.stdout)
            proc = subprocess.run(command(rules, '/usr/bin/touch', [str(work / 'made')]))
            self.assertEqual(proc.returncode, 0)
            proc = subprocess.run(command(rules, '/usr/bin/touch', [str(secret / 'made')]),
                                  capture_output=True)
            self.assertNotEqual(proc.returncode, 0)

    def test_network_and_symlink_escape_are_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            secret = root / 'private'
            work.mkdir()
            secret.mkdir()
            (secret / 'secret').write_text('protected')
            (work / 'escape').symlink_to(secret, target_is_directory=True)
            program = work / 'probe.c'
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            program.write_text("#include <sys/socket.h>\n#include <netinet/in.h>\nint main(void) { int fd=socket(AF_INET, SOCK_STREAM, 0); struct sockaddr_in a={.sin_family=AF_INET,.sin_port=htons(PORT),.sin_addr.s_addr=htonl(0x7f000001)}; return fd < 0 || connect(fd,(struct sockaddr *)&a,sizeof(a)) < 0 ? 0 : 1; }\n")
            program.write_text(program.read_text().replace('PORT', str(port)))
            binary = work / 'probe'
            subprocess.run(['/usr/bin/cc', str(program), '-o', str(binary)], check=True)
            rules = root / 'profile'
            rules.write_text(profile(work, [work], [work]))
            net = subprocess.run(command(rules, binary), capture_output=True)
            listener.close()
            self.assertEqual(net.returncode, 0, net.stderr)
            read = subprocess.run(command(rules, '/bin/cat', [str(work / 'escape/secret')]), capture_output=True)
            self.assertNotEqual(read.returncode, 0)
            self.assertNotIn(b'protected', read.stdout)
            write = subprocess.run(command(rules, '/usr/bin/touch', [str(work / 'escape/made')]), capture_output=True)
            self.assertNotEqual(write.returncode, 0)
            self.assertFalse((secret / 'made').exists())

    def test_shell_and_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / 'work'
            work.mkdir()
            rules = Path(tmp) / 'profile'
            rules.write_text(profile(work, [work, Path(sys.prefix), Path(sys.base_prefix)], [work]))
            subprocess.run(command(rules, '/bin/sh', ['-c', 'printf shell > shell-result']), cwd=work, check=True, capture_output=True)
            self.assertEqual((work / 'shell-result').read_text(), 'shell')
            env = {'HOME': str(work), 'TMPDIR': str(work), 'PATH': '/usr/bin:/bin'}
            subprocess.run(command(rules, sys.executable, ['-c', "open('python-result','w').write('python')"]), cwd=work, check=True, capture_output=True, env=env)
            self.assertEqual((work / 'python-result').read_text(), 'python')
            # The stock agent currently writes its shell transcript at a fixed
            # global /tmp prefix. Deny that until a per-attempt mapping exists.
            code = "import tempfile; tempfile.mkstemp(prefix='ds4_agent_output_', dir='/tmp')"
            denied = subprocess.run(command(rules, sys.executable, ['-c', code]), cwd=work, capture_output=True, env=env)
            self.assertNotEqual(denied.returncode, 0)
            self.assertIn(b'PermissionError', denied.stderr)

    def test_stock_temp_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            work.mkdir()
            existing = '/tmp/ds4_agent_output_ZzQ7p1'
            handle = os.open(existing, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(handle, b'preexisting')
                os.close(handle)
                rules = root / 'profile'
                rules.write_text(profile(work, [work, Path(sys.prefix), Path(sys.base_prefix)], [work], agent_tmp_existing=[existing]))
                env = {'HOME': str(work), 'TMPDIR': str(work), 'PATH': '/usr/bin:/bin'}
                bad = subprocess.run(command(rules, '/bin/cat', [existing]), cwd=work, env=env, capture_output=True)
                self.assertNotEqual(bad.returncode, 0)
                self.assertNotIn(b'preexisting', bad.stdout)
                program = work / 'mktemp.c'
                program.write_text('#include <stdlib.h>\n#include <stdio.h>\n#include <unistd.h>\nint main(void){char p[]="/tmp/ds4_agent_output_XXXXXX"; int f=mkstemp(p); if(f<0){perror("mkstemp");return 1;} if(write(f,"ok",2)!=2)return 2; close(f); FILE *s=fopen(p,"rb"); if(!s)return 3; char b[3]={0}; int n=fread(b,1,2,s); fclose(s); if(unlink(p))return 4; return n!=2||b[0]!=111||b[1]!=107;}\n')
                binary = work / 'mktemp'
                subprocess.run(['/usr/bin/cc', str(program), '-o', str(binary)], check=True)
                good = subprocess.run(command(rules, binary), cwd=work, env=env, capture_output=True)
                self.assertEqual(good.returncode, 0, good.stderr)
                nonmatch = subprocess.run(command(rules, '/bin/cat', ['/tmp/unrelated-private']), cwd=work, env=env, capture_output=True)
                self.assertNotEqual(nonmatch.returncode, 0)
            finally:
                os.unlink(existing)

    def test_rejects_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                profile(tmp, ['/'], [tmp])


if __name__ == '__main__':
    unittest.main()
