"""Run the Studio interface regression suite against an extracted desktop ZIP.

Invoke with the test copy's runtime/python.exe -I -B. Only the test harness
comes from the source tree. The UI, Python packages, sample, FFmpeg, models
and data directory must all belong to the same extracted product.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import unittest


def offline(event, args):
    if event in ('socket.connect', 'socket.sendto', 'socket.getaddrinfo',
                 'socket.gethostbyname', 'socket.gethostbyaddr'):
        raise PermissionError('Offline portable validation')


class RecordedResult(unittest.TextTestResult):
    """Capture names and wall times, without personal paths or console logs."""
    def startTestRun(self):
        self.records = []
        self.started = perf_counter()
        super().startTestRun()

    def startTest(self, test):
        self.test_start = perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        self.records.append(dict(test=test.id(), seconds=round(perf_counter()-self.test_start, 4)))
        super().stopTest(test)


def run(include_devices, report=None, *, tensor=False):
    if report is not None:
        report = report.resolve()
        if report.exists():
            raise FileExistsError(report)
    rt = Path(sys.executable).resolve().parent
    base = rt.parent
    if (not sys.flags.isolated or rt.name != 'runtime' or
            not (base/'GNM-Studio.exe').is_file() or not (rt/'python312._pth').is_file()):
        raise SystemExit('Use the desktop test copy: runtime/python.exe -I -B tools/validate_portable.py')
    sys.addaudithook(offline)
    tests = Path(__file__).resolve().parents[1]/'tests'
    if not (tests/'test_ui_live.py').is_file():
        raise SystemExit('The test harness must be part of the source package')
    cache = base/'data/cache'
    cache.mkdir(parents=True, exist_ok=True)
    for name in ('TEMP','TMP','TMPDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR','CUDA_CACHE_PATH','HF_HOME'):
        os.environ[name] = str(cache)
    for name in ('HF_HUB_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DO_NOT_TRACK','GNM_UI_FULL'):
        os.environ[name] = '1'
    for name in ('GNM_UI_CUDA','GNM_UI_DEVICES','GNM_UI_BENCH'):
        os.environ[name] = '1' if include_devices else '0'
    os.environ.update(TCL_LIBRARY=str(rt/'tcl/tcl8.6'), TK_LIBRARY=str(rt/'tcl/tk8.6'),
                      OTEL_SDK_DISABLED='true', OPENBLAS_NUM_THREADS='2',
                      GNM_UI_SAMPLE=str(base/'data/projects/First-Take'), GNM_UI_MODELS=str(base/'models'))
    os.environ.update(GNM_TEST_MODELS=str(base/'models'), GNM_TEST_TENSOR='1' if tensor else '0')
    os.chdir(base)
    import tempfile
    tempfile.tempdir = str(cache)
    from desktop import app, workflow
    from gnmstudio._files import file_digest
    from gnmstudio import api
    import av, cv2, numpy, PIL, tkinter
    for mod in (app, workflow, api, av, cv2, numpy, PIL, tkinter):
        if not Path(mod.__file__).resolve().is_relative_to(base):
            raise RuntimeError('Non-portable module '+mod.__name__)
    if Path(workflow.ffmpeg()).resolve() != base/'bin/ffmpeg.exe':
        raise RuntimeError('Unexpected FFmpeg')
    sys.path.append(str(tests))
    import test_ui_live, test_body_depth_ui, test_tensor_modes
    from desktop import body_depth, body_camera
    for mod in (test_ui_live, test_body_depth_ui, test_tensor_modes):
        if not Path(mod.__file__).resolve().is_relative_to(tests):
            raise RuntimeError('Unexpected test harness '+mod.__name__)
    for mod in (body_depth, body_camera):
        if not Path(mod.__file__).resolve().is_relative_to(base):
            raise RuntimeError('Non-portable module '+mod.__name__)
    cases = [test_ui_live.TestIntegratedStudio, test_body_depth_ui.DepthEditor,
             test_tensor_modes.TestTensorPanel]
    if tensor:
        cases.append(test_tensor_modes.TestTensorProduct)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(case) for case in cases)
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordedResult).run(suite)
    if not result.testsRun or not result.wasSuccessful() or (include_devices and result.skipped):
        raise SystemExit(1)
    if result.testsRun == len(result.skipped):
        raise SystemExit('No test was run')
    if report is not None:
        with (base/'bin/ffmpeg.exe').open('rb') as stream:
            ffmpeg_sha = file_digest(stream, 'sha256').hexdigest()
        data = dict(python=sys.version.split()[0], isolated=bool(sys.flags.isolated), all_devices=include_devices, tensor=tensor,
                    modules={x.__name__: x.__version__ for x in (av, cv2, numpy, PIL)},
                    ffmpeg_sha256=ffmpeg_sha, seconds=round(perf_counter()-result.started, 4),
                    count=result.testsRun, passed=result.testsRun-len(result.skipped),
                    skipped=[test.id() for test, reason in result.skipped], tests=result.records)
        with report.open('x', encoding='utf8') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
    print('Portable Studio validation passed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all-devices',action='store_true',help='Also test CUDA, LiteRT WebGPU and device selection')
    p.add_argument('--tensor',action='store_true',help='Also require both real SM 12.0 Tensor Core modes')
    p.add_argument('--report',type=Path,help='Optional new JSON file for the successful test summary')
    args=p.parse_args()
    run(args.all_devices, args.report, tensor=args.tensor)
