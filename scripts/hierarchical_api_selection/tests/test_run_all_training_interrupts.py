"""Atomic metadata and real dummy-process interruptions; no BERT or GPU use."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import unittest
from unittest.mock import patch

import test_run_all_training as original_tests

launcher = original_tests.launcher
SCRIPT = original_tests.SCRIPT


# A separate parent receives a REAL SIGINT after a real child is created but
# before the Popen wrapper returns it to launch_child's assignment.
PARENT_PROGRAM = r'''
import importlib.util,json,os,pathlib,signal,subprocess,sys,types
script,base,ignore_term=sys.argv[1],pathlib.Path(sys.argv[2]),sys.argv[3]=='yes'
spec=importlib.util.spec_from_file_location('dummy_parent_launcher',script)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.ROOT=base
m.engine=lambda:types.SimpleNamespace(choose_config=None)
m.check_space=lambda *args:None
job={'uid':'category_classification/dummy/root','task':'category_classification',
     'method':'holdout','estimated_model_bytes':1,'selection_runs':0}
root=base/'run'
plan={'fingerprint':'dummy','jobs':[job],'output':str(root),'environment':{'device':'cuda:0'}}
real_popen=subprocess.Popen
real_stop=m.stop_child
child=None;actions=[]
def spawn(command,**kwargs):
    global child
    code='import signal,time; '
    if ignore_term:code+='signal.signal(signal.SIGTERM,signal.SIG_IGN); '
    code+='print("READY",flush=True); time.sleep(60)'
    child=real_popen([sys.executable,'-u','-c',code,str(base)],**kwargs)
    (base/'child.pid').write_text(str(child.pid))
    if ignore_term:assert child.stdout.readline().strip()=='READY'
    terminate,kill,wait=child.terminate,child.kill,child.wait
    def terminate_record():actions.append('terminate');return terminate()
    def kill_record():actions.append('kill');return kill()
    def wait_record(timeout=None):actions.append('wait');return wait(timeout=timeout)
    child.terminate=terminate_record;child.kill=kill_record;child.wait=wait_record
    os.kill(os.getpid(),signal.SIGINT)
    return child
m.subprocess.Popen=spawn
m.stop_child=lambda process:real_stop(process,timeout=.15)
try:
    m.run_plan(plan,3)
except KeyboardInterrupt:
    assert child is not None and child.returncode is not None
    try:os.waitpid(child.pid,os.WNOHANG)
    except ChildProcessError:reaped=True
    else:reaped=False
    assert reaped
    marker=root/'classifiers'/job['uid']/'completed.json'
    progress=json.loads((root/'progress.json').read_text())
    failure=json.loads((root/'classifiers'/job['uid']/'attempt_0001/failure.json').read_text())
    assert not marker.exists() and progress['completed']==0 and progress['state']=='interrupted'
    assert failure['interrupted'] and not (root/'all_completed.json').exists()
    (base/'proof.json').write_text(json.dumps({'pid':child.pid,'returncode':child.returncode,
       'reaped':reaped,'actions':actions,'completion_exists':marker.exists(),
       'interrupt_before_Popen_return':True,'progress_state':progress['state']}))
    raise SystemExit(130)
else:raise AssertionError('SIGINT was lost')
'''


class InterruptFixTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = original_tests.LauncherTests()
        self.fixtures.setUp()
        self.addCleanup(self.fixtures.doCleanups)
        self.root = self.fixtures.root

    def test_a_atomic_json_keeps_structure_and_fsyncs_before_replace(self):
        path = self.root / 'completed.json'
        data = {'uid': '日本語', 'fingerprint': 'v1', 'verification': {'files': {'model': 'hash'}}}
        events = []
        real_sync, real_replace = os.fsync, os.replace
        def sync(fd):
            events.append('fsync')
            return real_sync(fd)
        def replace(source, destination):
            events.append('replace')
            return real_replace(source, destination)
        with patch.object(launcher.os, 'fsync', side_effect=sync), patch.object(launcher.os, 'replace', side_effect=replace):
            launcher.exclusive(path, data)
        self.assertEqual(events, ['fsync', 'replace'])
        self.assertEqual(launcher.read(path), data)
        self.assertEqual(set(self.root.iterdir()), {path})
        with self.assertRaises(FileExistsError):
            launcher.exclusive(path, {})
        self.assertEqual(launcher.read(path), data)

    def test_b_partial_temporary_write_preserves_formal_json(self):
        path = self.root / 'completed.json'
        launcher.exclusive(path, {'already_completed': ['a', 'b']})
        before = path.read_bytes()
        real_fdopen = os.fdopen
        @contextlib.contextmanager
        def broken(fd, mode):
            with real_fdopen(fd, mode) as stream:
                class PartialWriter:
                    def write(self, text):
                        stream.write(text[:7])
                        stream.flush()
                        raise OSError('injected partial write')
                yield PartialWriter()
        with patch.object(launcher.os, 'fdopen', side_effect=broken):
            with self.assertRaisesRegex(OSError, 'partial write'):
                launcher.atomic(path, {'new': 'content'})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(launcher.read(path), {'already_completed': ['a', 'b']})
        self.assertEqual(set(self.root.iterdir()), {path})

    def test_b_first_publication_interrupted_leaves_no_formal_json(self):
        path = self.root / 'completed.json'
        with patch.object(launcher.json, 'dumps', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                launcher.exclusive(path, {'uid': 'new'})
        self.assertFalse(path.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_c_replace_failure_preserves_old_record_and_removes_temporary(self):
        path = self.root / 'completed.json'
        launcher.exclusive(path, {'already_completed': ['a']})
        before = path.read_bytes()
        with patch.object(launcher.os, 'replace', side_effect=OSError('injected replace failure')) as replace:
            with self.assertRaisesRegex(OSError, 'replace failure'):
                launcher.atomic(path, {'new': True})
        temporary, destination = replace.call_args.args
        self.assertEqual(Path(temporary).parent, path.parent)
        self.assertEqual(destination, path)
        self.assertFalse(Path(temporary).exists())
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(launcher.read(path), {'already_completed': ['a']})

    def test_d_corrupt_completion_stops_resume_without_overwrite(self):
        job = self.fixtures.fixture()
        run = self.root / 'run'
        directory = run / 'classifiers' / job['uid']
        directory.mkdir(parents=True)
        marker = directory / 'completed.json'
        marker.write_text('{"uid":')
        before = marker.read_bytes()
        launcher.exclusive(run / 'run_manifest.json', {'fingerprint': 'v1'})
        plan = {'fingerprint': 'v1', 'jobs': [job], 'output': str(run)}
        with patch.object(launcher, 'launch_child') as child:
            with self.assertRaisesRegex(ValueError, 'manual inspection/recovery required'):
                launcher.run_plan(plan, 3)
            child.assert_not_called()
        self.assertEqual(marker.read_bytes(), before)
        self.assertFalse((run / 'all_completed.json').exists())
        self.assertFalse((run / 'progress.json').exists())
        self.assertFalse(any(p.name.startswith('attempt_') for p in directory.iterdir()))

    def dummy_parent(self, ignore_term):
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        result = None
        try:
            result = subprocess.run([sys.executable, '-u', '-c', PARENT_PROGRAM,
                                     str(SCRIPT), str(self.root), 'yes' if ignore_term else 'no'],
                                    capture_output=True, text=True, env=env, timeout=20)
            self.assertEqual(result.returncode, 130, result.stdout + result.stderr)
            proof = launcher.read(self.root / 'proof.json')
            self.assertTrue(proof['reaped'])
            self.assertTrue(proof['interrupt_before_Popen_return'])
            self.assertFalse(proof['completion_exists'])
            self.assertEqual(proof['progress_state'], 'interrupted')
            self.assertEqual(proof['actions'][0], 'terminate')
            self.assertIn('wait', proof['actions'])
            with self.assertRaises(ProcessLookupError):
                os.kill(proof['pid'], 0)
            print('dummy_process_proof=' + json.dumps(proof, sort_keys=True), flush=True)
            return proof
        finally:
            # Test-only emergency cleanup of this dummy's isolated process group.
            pidfile = self.root / 'child.pid'
            if pidfile.exists():
                pid = int(pidfile.read_text())
                cmdline = Path(f'/proc/{pid}/cmdline')
                if cmdline.exists() and str(self.root).encode() in cmdline.read_bytes():
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(pid, signal.SIGKILL)

    def test_e_real_sigint_after_spawn_before_assignment_reaps_child(self):
        proof = self.dummy_parent(False)
        self.assertNotIn('kill', proof['actions'])
        self.assertEqual(proof['returncode'], -signal.SIGTERM)

    def test_f_ignoring_terminate_requires_kill_and_wait(self):
        proof = self.dummy_parent(True)
        self.assertIn('kill', proof['actions'])
        self.assertEqual(proof['returncode'], -signal.SIGKILL)
        self.assertGreaterEqual(proof['actions'].count('wait'), 2)

    def test_g_resume_preserves_success_and_retries_only_incomplete_job(self):
        first = self.fixtures.fixture('category_classification/a/root')
        second = self.fixtures.fixture('category_classification/b/root')
        run = self.root / 'run'
        plan = {'fingerprint': 'v1', 'jobs': [first, second], 'output': str(run)}
        calls = []
        def child(root, job, attempt, plan):
            calls.append(job['uid'])
            if job is second and attempt.name == 'attempt_0001':
                raise KeyboardInterrupt
            self.fixtures.artifacts(attempt / 'artifacts', job)
            return 0
        with patch.object(launcher, 'launch_child', side_effect=child), patch.object(launcher, 'check_space'), patch('sys.stdout', new=io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                launcher.run_plan(plan, 3)
            marker = run / 'classifiers' / first['uid'] / 'completed.json'
            model = marker.parent / 'attempt_0001/artifacts/model_weights.pth'
            marker_bytes, model_bytes = marker.read_bytes(), model.read_bytes()
            self.assertEqual(launcher.read(run / 'progress.json')['completed'], 1)
            self.assertFalse((run / 'classifiers' / second['uid'] / 'completed.json').exists())
            launcher.run_plan(plan, 3)
        self.assertEqual(calls, [first['uid'], second['uid'], second['uid']])
        self.assertEqual(marker.read_bytes(), marker_bytes)
        self.assertEqual(model.read_bytes(), model_bytes)
        self.assertEqual(launcher.read(run / 'all_completed.json')['count'], 2)

    def test_popen_error_preserves_original_exception(self):
        attempt = self.root / 'attempt'
        attempt.mkdir()
        error = OSError('dummy spawn failure')
        with patch.object(launcher.subprocess, 'Popen', side_effect=error), patch.object(launcher, 'stop_child') as stop:
            with self.assertRaises(OSError) as caught:
                launcher.launch_child(self.root, {'uid': 'dummy'}, attempt,
                                      {'fingerprint': 'v1', 'environment': {'device': 'cuda:0'}})
        self.assertIs(caught.exception, error)
        stop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
