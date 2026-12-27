using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;
using System.Reflection;
[assembly:AssemblyTitle("GNM Studio")]
[assembly:AssemblyVersion("1.7.0.0")]
[assembly:AssemblyProduct("GNM Studio")]
[assembly:AssemblyFileVersion("1.7.0.0")]
class App {
    [STAThread] static void Main(string[] args) {
        try {
            string baseDir=AppDomain.CurrentDomain.BaseDirectory;
            bool full=args.Length==1 && args[0]=="--check-full";
            bool check=full || (args.Length==1 && args[0]=="--check");
            string runtime=Path.Combine(baseDir,"runtime");
            string venv=Path.Combine(baseDir,".venv");
            bool portable=Directory.Exists(runtime);
            string pythonDir=portable ? runtime : Path.Combine(venv,"Scripts");
            string bin=Path.Combine(pythonDir, check?"python.exe":"pythonw.exe");
            if (!portable && (File.Exists(Path.Combine(venv,".gnm-setup-pending")) ||
                !File.Exists(Path.Combine(venv,"pyvenv.cfg")) || !File.Exists(bin))) {
                throw new FileNotFoundException("本目录尚未完成 Python 环境配置。首次使用 GitHub 程序版，请在当前目录运行 setup-studio.cmd。完整离线版请先解压全部文件。");
            }
            if(portable && !File.Exists(Path.Combine(runtime,"python312._pth")))
                throw new FileNotFoundException("离线运行环境不完整。请重新解压完整的 runtime 目录。");
            // Recovery must run before loading updated application modules.
            foreach(string file in new string[]{bin, Path.Combine(baseDir,check?"check.py":"gnm_update.py")}) {
                if (!File.Exists(file)) throw new FileNotFoundException("缺少 "+file+"，请将程序包完整解压到可写目录。");
            }
            var p=new ProcessStartInfo(bin, "-I -B -X utf8 " + (full ? "check.py --full" : check ? "check.py" : "gnm_update.py"));
            p.WorkingDirectory=baseDir;
            p.UseShellExecute=false;
            p.CreateNoWindow=true;
            string cache=Path.Combine(baseDir,"data","cache");
            Directory.CreateDirectory(cache);
            foreach(string k in new string[]{"TEMP","TMP","TMPDIR","NUMBA_CACHE_DIR","XDG_CACHE_HOME","CUDA_CACHE_PATH","HF_HOME"}) p.EnvironmentVariables[k]=cache;
            foreach(string k in new string[]{"HF_HUB_DISABLE_TELEMETRY","DO_NOT_TRACK","HF_HUB_OFFLINE","PYTHONUTF8"}) p.EnvironmentVariables[k]="1";
            p.EnvironmentVariables["OPENBLAS_NUM_THREADS"]="2";
            p.EnvironmentVariables["OTEL_SDK_DISABLED"]="true";
            if(portable) {
                p.EnvironmentVariables["TCL_LIBRARY"]=Path.Combine(baseDir,"runtime","tcl","tcl8.6");
                p.EnvironmentVariables["TK_LIBRARY"]=Path.Combine(baseDir,"runtime","tcl","tk8.6");
            } else {
                p.EnvironmentVariables.Remove("TCL_LIBRARY");
                p.EnvironmentVariables.Remove("TK_LIBRARY");
            }
            p.EnvironmentVariables.Remove("VIRTUAL_ENV");
            p.EnvironmentVariables.Remove("PYTHONHOME");
            p.EnvironmentVariables.Remove("PYTHONPATH");
            p.EnvironmentVariables.Remove("PYTHONSTARTUP");
            Process child=Process.Start(p);
            if(check){child.WaitForExit();Environment.ExitCode=child.ExitCode;}
        } catch(Exception ex) {
            MessageBox.Show(ex.Message,"GNM Studio",MessageBoxButtons.OK,MessageBoxIcon.Error);
            Environment.ExitCode=1;
        }
    }
}
