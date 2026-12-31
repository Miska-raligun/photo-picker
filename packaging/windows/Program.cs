using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

sealed class Studio : Form {
    readonly WebView2 view = new() { Dock = DockStyle.Fill };
    readonly Process server = new();
    readonly string token = Guid.NewGuid().ToString("N");
    bool started, closing;

    [STAThread]
    static void Main() {
        using var mutex = new Mutex(true, @"Local\PhotoPickStudio", out bool first);
        if (!first) {
            MessageBox.Show("PhotoPick is already running.\nPhotoPick 已在运行。");
            return;
        }
        Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);
        Application.EnableVisualStyles();
        Application.Run(new Studio());
    }

    Studio() {
        Text = "PhotoPick";
        Icon = System.Drawing.Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        MinimumSize = new Size(820, 580);
        Size = new Size(1280, 850);
        StartPosition = FormStartPosition.CenterScreen;
        Controls.Add(view);
        Shown += async (_, _) => {
            try { await StartStudio(); }
            catch (Exception e) {
                if (!closing) {
                    MessageBox.Show(this, e.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
                    Close();
                }
            }
        };
    }

    async Task StartStudio() {
        string home = AppContext.BaseDirectory;
        var info = new ProcessStartInfo(Path.Combine(home, "photo-pick-server.exe")) {
            WorkingDirectory = home, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true
        };
        info.Environment["PHOTO_PICK_MODELS_DIR"] = Path.Combine(home, "models");
        info.Environment["PHOTO_PICK_TOKEN"] = token;
        info.Environment["PHOTO_PICK_DESKTOP"] = "1";
        info.Environment["PHOTO_PICK_BIND"] = "127.0.0.1:27777";
        server.StartInfo = info;
        var ready = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        server.OutputDataReceived += (_, e) => {
            if (e.Data == "PHOTO_PICK_READY") ready.TrySetResult(true);
            if (e.Data == null) ready.TrySetException(new IOException(
                "Local service stopped. Check port 27777.\n本地服务已退出，请检查端口 27777。"));
        };
        server.Exited += (_, _) => {
            if (!closing && IsHandleCreated) BeginInvoke(new Action(() => {
                if (closing) return;
                MessageBox.Show(this, "Local service stopped. Check port 27777.\n本地服务已退出，请检查端口 27777。", Text);
                Close();
            }));
        };
        server.EnableRaisingEvents = true;
        started = server.Start();
        server.BeginOutputReadLine();
        await ready.Task.WaitAsync(TimeSpan.FromSeconds(30));
        if (closing) return;
        var profile = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "PhotoPick", "WebView");
        var env = await CoreWebView2Environment.CreateAsync(null, profile);
        if (closing) return;
        await view.EnsureCoreWebView2Async(env);
        if (closing) return;
        const string origin = "http://127.0.0.1:27777/";
        var core = view.CoreWebView2;
        void ConfigureLocalView(CoreWebView2 browser) {
            browser.AddWebResourceRequestedFilter(origin + "api/*", CoreWebView2WebResourceContext.All);
            browser.WebResourceRequested += (_, e) => {
                if (e.Request.Uri.StartsWith(origin + "api/", StringComparison.Ordinal))
                    e.Request.Headers.SetHeader("Authorization", "Bearer " + token);
            };
            browser.NavigationStarting += (_, e) => {
                if (!e.Uri.StartsWith(origin, StringComparison.Ordinal)) e.Cancel = true;
            };
        }
        ConfigureLocalView(core);
        core.NewWindowRequested += async (_, e) => {
            e.Handled = true;
            if (!e.Uri.StartsWith(origin, StringComparison.Ordinal)) return;
            var uri = e.Uri;
            var popup = new Form { Text = Text, Icon = Icon, Size = Size, StartPosition = FormStartPosition.CenterParent };
            var child = new WebView2 { Dock = DockStyle.Fill };
            popup.Controls.Add(child);
            popup.Show(this);
            try {
                await child.EnsureCoreWebView2Async(env);
                if (popup.IsDisposed) return;
                ConfigureLocalView(child.CoreWebView2);
                child.CoreWebView2.Navigate(uri);
            } catch (Exception ex) {
                if (!popup.IsDisposed) { MessageBox.Show(popup, ex.Message); popup.Close(); }
            }
        };
        // The installer test waits for both the rendered React shell and an
        // authenticated API round trip (a working health probe alone is insufficient).
        if (Environment.GetEnvironmentVariable("PHOTO_PICK_SMOKE") == "1") {
            core.WebMessageReceived += (_, e) => {
                if (e.Source.StartsWith(origin, StringComparison.Ordinal) && e.WebMessageAsJson == "\"ready\"")
                    Text = "PhotoPick - Ready";
            };
            core.NavigationCompleted += async (_, e) => {
                if (!e.IsSuccess || closing) return;
                try {
                    await core.ExecuteScriptAsync("""
                        fetch('/api/info').then(r => {
                          if (!r.ok) return;
                          const timer = setInterval(() => {
                            if (document.querySelector('.studio-nav')) {
                              clearInterval(timer);
                              window.chrome.webview.postMessage('ready');
                            }
                          }, 100);
                        });
                        """);
                } catch (Exception) when (closing) { }
            };
        }
        core.Navigate(origin);
    }

    protected override void OnFormClosed(FormClosedEventArgs e) {
        closing = true;
        view.Dispose();
        if (started && !server.HasExited) {
            try {
                server.StandardInput.Close();
                if (!server.WaitForExit(8000)) server.Kill(true);
            } catch (InvalidOperationException) { }
        }
        server.Dispose();
        base.OnFormClosed(e);
    }
}
