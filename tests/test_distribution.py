"""Separate staging, failed build protection and package completeness."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import subprocess
import sys
import unittest
import zipfile


ROOT=Path(__file__).resolve().parents[1]


class Distribution(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.build=Path(t.name)/'发行 试验'

    def script(self,name,*options,success=True):
        result=subprocess.run([sys.executable,'-I','-B','-S',str(ROOT/'tools'/name),*map(str,options)],
                              cwd=ROOT,capture_output=True,text=True,encoding='utf8',errors='replace')
        self.assertEqual(result.returncode==0,success,result.stdout+result.stderr)
        return result

    def test_launcher_metadata_tracks_desktop_version(self):
        from gnmstudio import __version__
        launcher=(ROOT/'tools/launcher.cs').read_text('utf8')
        for key in ('AssemblyVersion','AssemblyFileVersion'):
            with self.subTest(key=key):
                self.assertIn(f'[assembly:{key}("{__version__}.0")]',launcher)

    def test_build_plugin_without_desktop_dependencies(self):
        self.script('portable.py','--only','plugin','--output',self.build)
        self.assertFalse((self.build/'GNM-Studio').exists())
        out=self.build/'artifacts'/'test'
        self.script('package.py','--only','plugin','--build-dir',self.build,'--output',out)
        bundle=out/'ComfyUI_GNM.zip'
        self.script('verify_archive.py',bundle,'--extract',self.build/'check')
        with zipfile.ZipFile(bundle) as z:
            self.assertTrue(all(name.startswith('ComfyUI_GNM/') for name in z.namelist()))
            self.assertIn('ComfyUI_GNM/extras/06_RepairShot.json',z.namelist())
            self.assertIn('ComfyUI_GNM/extras/07_Animation.json',z.namelist())
            self.assertIn('ComfyUI_GNM/extras/08_ResumeTake.json',z.namelist())
            for name in ('gnm_tensor.dll','tensor.py','tensor_runtime.json','tensor_kernels.cu','exact_ops.cuh'):
                self.assertIn('ComfyUI_GNM/gnmstudio/cuda/'+name,z.namelist())
            self.assertIn('ComfyUI_GNM/cache.py',z.namelist())
            for name in ('body.py','body_glb.py','body_motion.py','body_ik.py','body_recovery.py'):
                self.assertNotIn('ComfyUI_GNM/gnmstudio/'+name,z.namelist())
            # The upstream prediction/models subpackage contains Python code.
            for name in z.namelist():
                path=Path(name)
                self.assertNotIn(path.parts[1].lower(),{'desktop','models','runtime'})
                self.assertNotIn(path.suffix.lower(),{'.tflite','.exe'})
                self.assertNotIn('roadmap.md',[part.lower() for part in path.parts])
        # Accidentally building over an existing file must not replace the archive.
        original=bundle.stat().st_mtime_ns
        self.script('package.py','--only','plugin','--build-dir',self.build,'--output',out,success=False)
        self.assertEqual(original,bundle.stat().st_mtime_ns)

    def test_program_staging_excludes_loose_weights_at_every_level(self):
        from unittest.mock import patch
        from tools import portable
        source=self.build/'src'
        core=source/'gnmstudio'
        for sub in (core,core/'nested',source/'ComfyUI_GNM'):
            sub.mkdir(parents=True)
            for name in ('loose.ONNX','cache.bin','gnm_body.npz','gnm_head.npz','gnm_openxr_head.npz'):
                (sub/name).write_bytes(b'not a program file')
            (sub/'code.py').write_bytes(b'')
        from tools.package import PRACTICE
        for name in ('NOTICE.md','pyproject.toml',*('examples/Workflow-Media/'+n for n in PRACTICE)):
            dest=source/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(b'')
        out=self.build/'out'
        with patch.object(portable,'ROOT',source),patch.object(portable,'OUT',out/'GNM-Studio'):
            portable.sync_plugin()
            portable.sync_desktop()
        self.assertEqual(len(list(out.rglob('code.py'))),5)
        self.assertFalse([p for p in out.rglob('*') if p.suffix.lower() in {'.npz','.onnx','.bin'}])

    def test_guards_precede_copy_or_compile(self):
        existing=self.build/'GNM-Studio'/'data/projects/First-Take'
        existing.mkdir(parents=True)
        marker=existing/'scene.json'
        marker.write_bytes(b'changed locally')
        for options in [('--example','--runtime'),('--models','--guide-dir',self.build/'missing'),
                        ('--only','plugin','--models')]:
            self.script('portable.py','--output',self.build,*options,success=False)
            self.assertEqual([p for p in self.build.rglob('*') if p.is_file()],[marker])
            self.assertEqual(marker.read_bytes(),b'changed locally')

    def test_desktop_staging_excludes_native_host(self):
        self.script('portable.py','--only','desktop','--example','--output',self.build)
        self.assertFalse((self.build/'ComfyUI_GNM').exists())
        app=self.build/'GNM-Studio'
        self.assertTrue((app/'data/projects/First-Take/scene.json').is_file())
        for relative in ('desktop/benchmark_ui.py','desktop/shot_editor.py','gnmstudio/repair.py'):
            self.assertEqual((app/relative).read_bytes(),(ROOT/relative).read_bytes())

    def test_installed_integrity_check_is_read_only(self):
        root=self.build
        files=['GNM-Studio-Windows-x64.zip','GNM-Studio-Source.zip','ComfyUI_GNM.zip',
               'GNM-Studio-Windows-x64-App.zip']
        expanded=['GNM-Studio/软件.txt','ComfyUI_GNM/__init__.py']
        def record(name):
            digest=hashlib.sha256((root/name).read_bytes()).hexdigest()
            return f'{digest}  {name}\n'
        for name in files+expanded:
            path=root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(name.encode())
        listing='验收记录/展开文件.sha256'
        (root/listing).parent.mkdir()
        (root/listing).write_text(''.join(map(record,expanded)),'utf8')
        manifest=root/'SHA256SUMS.txt'
        manifest.write_text(''.join(map(record,files+[listing])),'utf8')
        known=hashlib.sha256(manifest.read_bytes()).hexdigest()
        self.script('verify_release.py',root,'--manifest-sha256',known)
        self.script('verify_release.py',root,'--manifest-sha256','0'*64,success=False)
        (root/expanded[0]).write_bytes(b'changed content')
        self.script('verify_release.py',root,success=False)
        self.assertEqual((root/expanded[0]).read_bytes(),b'changed content')
        self.script('verify_release.py',root,'--archives-only')
        (root/listing).write_bytes(b'')
        self.script('verify_release.py',root,success=False)
        (root/files[-1]).write_bytes(b'')
        self.script('verify_release.py',root,'--archives-only',success=False)

    def test_reviewed_renderer_inventory_and_missing_files(self):
        from desktop import quality
        from tools import prepare_render, verify_archive
        from zipfile import ZipFile
        self.assertEqual(quality.LOCK, prepare_render.LOCK)
        self.assertEqual(quality.LOCK, verify_archive.RENDER_LOCK)
        self.assertEqual(quality.LOCK_310, prepare_render.LOCK_310)
        self.assertNotEqual(quality.LOCK, quality.LOCK_310)
        invalid = self.build/"forged"
        invalid.mkdir(parents=True)
        (invalid/"manifest.json").write_bytes(b'{"wheels":{},"files":{}}')
        with self.assertRaisesRegex(ValueError, "reviewed release"):
            prepare_render.verify(invalid)
        prefix = "GNM-Studio/"
        path = prefix+"runtime/gnm_render/manifest.json"
        with ZipFile(self.build/"incomplete.zip","w") as z:
            self.assertEqual(verify_archive.render_hashes(z,[],prefix,False),{})
            with self.assertRaisesRegex(ValueError,"manifest"):
                verify_archive.render_hashes(z,[],prefix,True)
            z.writestr(path,(invalid/"manifest.json").read_bytes())
            with self.assertRaisesRegex(ValueError,"lock mismatch"):
                verify_archive.render_hashes(z,z.namelist(),prefix,True)
        if (quality.runtime()/"manifest.json").is_file():
            manifest = (quality.runtime()/"manifest.json").read_bytes()
            with ZipFile(self.build/"partial.zip","w") as z:
                z.writestr(path,manifest)
                # Only the Python 3.12 renderer may ship in the offline archive.
                if sys.version_info[:2] == (3, 10):
                    self.assertEqual(hashlib.sha256(manifest).hexdigest(), quality.LOCK_310)
                    prepare_render.verify(quality.runtime(), version="3.10")
                    with self.assertRaisesRegex(ValueError, "reviewed release"):
                        prepare_render.verify(quality.runtime())
                    reason = "lock mismatch"
                else:
                    self.assertEqual(hashlib.sha256(manifest).hexdigest(), quality.LOCK)
                    reason = "incomplete isolated"
                with self.assertRaisesRegex(ValueError, reason):
                    verify_archive.render_hashes(z,z.namelist(),prefix,True)

    def test_manifest_scope(self):
        from tools.verify_release import _local_file
        for name in ('../outside','a/../b','/absolute','C:/other','a:b','dir\\file',
                     '//outside/file','a/./file','a/CON','../','file.',''):
            with self.assertRaises(ValueError):
                _local_file(self.build,name)

    def test_welcome_checks_both_animation_importers(self):
        from unittest.mock import patch
        from tools import welcome
        desktop = self.build / "GNM-Studio/desktop"
        desktop.mkdir(parents=True)
        page = self.build / "开始使用.html"
        page.write_text("139 秒功能演示 2 分 19 秒 " + welcome.IMPORT_HELP, "utf8")
        for name in ("BODY.md", "Blender_GNM.md", "Live2D_Clock.md"):
            (desktop / name).write_bytes((ROOT / "desktop" / name).read_bytes())
        with patch.object(welcome, "demo_duration", return_value=139):
            for name in ("Blender_GNM.py", "body_blender.py"):
                with self.assertRaisesRegex(ValueError, name):
                    welcome.verify(page)
                (desktop / name).write_bytes((ROOT / "desktop" / name).read_bytes())
            welcome.verify(page)
            page.write_text(page.read_text("utf8").replace("desktop/body_blender.py", "desktop/Blender_GNM.py"), "utf8")
            with self.assertRaisesRegex(ValueError, "body_blender"):
                welcome.verify(page)
