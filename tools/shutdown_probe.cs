// Test helper for verify_studio_shutdown.py. Runs one fixture on a new,
// never activated Windows desktop. No caller-supplied PID or HWND is accepted.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;

static class ShutdownProbe {
    const string User = "user32.dll";
    [DllImport(User, CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr CreateDesktopW(string name, IntPtr device, IntPtr mode, uint flags, uint access, IntPtr attrs);
    [DllImport(User)] static extern bool SetThreadDesktop(IntPtr desktop);
    [DllImport(User)] static extern bool CloseDesktop(IntPtr desktop);
    [DllImport(User)] static extern IntPtr GetThreadDesktop(uint thread);
    [DllImport("kernel32.dll")] static extern uint GetCurrentThreadId();
    [DllImport(User, CharSet=CharSet.Unicode)]
    static extern bool GetUserObjectInformationW(IntPtr obj, int index, StringBuilder s, uint bytes, out uint needed);
    [DllImport(User)] static extern uint GetWindowThreadProcessId(IntPtr h, out int pid);
    [DllImport(User)] static extern IntPtr GetWindow(IntPtr h, int mode);
    [DllImport(User)] static extern bool IsWindowVisible(IntPtr h);
    [DllImport(User)] static extern bool IsWindowEnabled(IntPtr h);
    [DllImport(User, CharSet=CharSet.Unicode)]
    static extern int GetClassNameW(IntPtr h, StringBuilder name, int length);
    [DllImport(User, SetLastError=true)]
    static extern bool PostMessageW(IntPtr h, uint msg, IntPtr w, IntPtr l);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);

    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)]
    struct Startup {
        public int cb;
        public string reserved,desktop,title;
        public int x,y,w,h,cx,cy,attr,flags;
        public short show,size;
        public IntPtr buf,stdin,stdout,stderr;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct Child {public IntPtr process,thread; public int id,tid;}
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool CreateProcessW(string app, StringBuilder args, IntPtr procAttr, IntPtr threadAttr,
        bool inherit, uint flags, IntPtr env, string cwd, ref Startup startup, out Child child);

    static void Require(bool ok, string message) {
        if (!ok) throw new InvalidOperationException(message);
    }
    static void CheckDesktop(string expected) {
        var name = new StringBuilder(256);
        IntPtr desktop = GetThreadDesktop(GetCurrentThreadId());
        Require(GetUserObjectInformationW(desktop, 2, name, 512, out _) && name.ToString()==expected,
                "No isolated test desktop");
    }
    static string Quote(string path) {
        Require(!path.Contains('"'), "Invalid path");
        return "\""+path+"\"";
    }
    static void WaitFile(Process child, string path) {
        var elapsed = Stopwatch.StartNew();
        while (!File.Exists(path)) {
            Require(!child.HasExited && elapsed.ElapsedMilliseconds < 30000, "Fixture did not become ready");
            Thread.Sleep(15);
        }
    }
    static bool VerifyRoot(Process child, int thread, IntPtr root, string desktop) {
        CheckDesktop(desktop);
        child.Refresh(); // Required: model the original process-based shutdown check.
        bool selected = child.MainWindowHandle == root;
        var cls = new StringBuilder(128);
        Require(root!=IntPtr.Zero && GetWindowThreadProcessId(root, out int pid)==thread && pid==child.Id &&
                GetClassNameW(root, cls, cls.Capacity)>0 && cls.ToString()=="TkTopLevel" &&
                IsWindowVisible(root) && IsWindowEnabled(root) && GetWindow(root, 4)==IntPtr.Zero &&
                (!selected || child.Responding),
                "Test window identity or state changed; no close sent");
        return selected;
    }
    static void Exercise(string desktop, string python, string script, string dir, string scenario) {
        CheckDesktop(desktop);
        var startup = new Startup {cb=Marshal.SizeOf<Startup>(), desktop=desktop};
        var command = new StringBuilder(Quote(python)+" -B "+Quote(script)+" --fixture "+Quote(dir)+
                                        " "+Quote(desktop)+" "+Quote(scenario));
        const uint NoWindow = 0x08000000;
        Require(CreateProcessW(python, command, IntPtr.Zero, IntPtr.Zero, false, NoWindow, IntPtr.Zero,
                               dir, ref startup, out Child launched), "Could not create isolated child");
        CloseHandle(launched.thread);
        try {
            using var child = Process.GetProcessById(launched.id);
            _ = child.Handle;
            var attempts = new List<object>();
            if (scenario=="state") {
                Require(child.WaitForExit(90000), "State checks timed out");
            } else {
                WaitFile(child, Path.Combine(dir, "ready"));
                IntPtr root = new IntPtr(long.Parse(File.ReadAllText(Path.Combine(dir, "root"))));
                VerifyRoot(child, launched.tid, root, desktop);
                File.WriteAllText(Path.Combine(dir, "trigger"), "");
                WaitFile(child, Path.Combine(dir, "shown"));
                int count = scenario=="dirty" ? 2 : 1;
                for (int step=0; step<count; ++step) {
                    bool selected = VerifyRoot(child, launched.tid, root, desktop);
                    // Record the class only. Titles can contain user data.
                    var observed = new StringBuilder(128);
                    if (child.MainWindowHandle != IntPtr.Zero)
                        GetClassNameW(child.MainWindowHandle, observed, observed.Capacity);
                    var timer = Stopwatch.StartNew();
                    bool signal;
                    int? error = null;
                    string method = "CloseMainWindow";
                    // A system helper can precede the Tk application in the
                    // enumeration. Never send a message to that other window.
                    if (!selected || scenario=="wm_close" || scenario=="system_close") {
                        bool system = scenario=="system_close";
                        method = system ? "SC_CLOSE" : "WM_CLOSE";
                        signal = PostMessageW(root, system ? 0x0112u : 0x0010u,
                                              system ? new IntPtr(0xf060) : IntPtr.Zero, IntPtr.Zero);
                        error = Marshal.GetLastWin32Error();
                    } else {
                        signal = child.CloseMainWindow();
                    }
                    bool exited = child.WaitForExit(step+1==count ? 45000 : 700);
                    attempts.Add(new {matched_root=true,process_selected_root=selected,
                                      process_window_class=observed.ToString(),root_class="TkTopLevel",
                                      method,signal,error,
                                      exited,elapsed_ms=timer.ElapsedMilliseconds});
                    if (exited || !signal) break;
                }
            }
            var result = new {runtime=Environment.Version.ToString(), isolated=true, attempts,
                              exit_code=child.HasExited ? (int?)child.ExitCode : null};
            File.WriteAllText(Path.Combine(dir,"controller.json"),JsonSerializer.Serialize(result));
            Require(child.HasExited && child.ExitCode==0,"The test child did not exit cleanly");
        } catch (InvalidOperationException error) {
            File.WriteAllText(Path.Combine(dir,"diagnostic.txt"),error.Message);
            throw;
        } finally {
            CloseHandle(launched.process);
            File.WriteAllText(Path.Combine(dir,"stop"),"");
        }
    }
    static int Main(string[] args) {
        if (args.Length!=4) return 2;
        var previous = GetThreadDesktop(GetCurrentThreadId());
        string name = "GNM_Offscreen_"+Guid.NewGuid().ToString("N");
        var desktop = CreateDesktopW(name, IntPtr.Zero, IntPtr.Zero, 0, 0x01ff, IntPtr.Zero);
        try {
            Require(desktop!=IntPtr.Zero && SetThreadDesktop(desktop), "Private desktop unavailable");
            Exercise(name,Path.GetFullPath(args[0]),Path.GetFullPath(args[1]),Path.GetFullPath(args[2]),args[3]);
            return 0;
        } catch (Exception error) {
            Console.Error.WriteLine(error.Message);
            return 1;
        } finally {
            SetThreadDesktop(previous);
            if (desktop!=IntPtr.Zero) CloseDesktop(desktop);
        }
    }
}
