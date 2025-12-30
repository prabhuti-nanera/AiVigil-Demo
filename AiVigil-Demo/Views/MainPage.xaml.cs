using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media.Imaging;
using Windows.Storage.Pickers;
using WinRT.Interop;
using System.Diagnostics;
using System.Text.Json;
using System.IO;
using WinRT;
using System.Collections.ObjectModel;

namespace AiVigil.Views
{
    public partial class MainPage : Page
    {
        private string? videoPath;
        private string? refImagePath;
        private string outputDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "AiVigilOutput");
        private string? lastRunDir;
        private nint hWnd;
        private readonly ObservableCollection<FrameItem> frames = new ObservableCollection<FrameItem>();
        private readonly System.Diagnostics.Stopwatch execWatch = new System.Diagnostics.Stopwatch();
        private bool depsEnsured = false;
        private readonly DispatcherTimer execTimer = new DispatcherTimer() { Interval = TimeSpan.FromMilliseconds(500) };

        private sealed class FrameItem
        {
            public string Timestamp { get; set; } = string.Empty;
            public string Path { get; set; } = string.Empty;
            public string FileName { get; set; } = string.Empty;
            public int Count { get; set; } = 0;
            public string DisplayText => Count > 0 ? $"{Timestamp} - {Count} - {FileName}" : $"{Timestamp} - {FileName}";
        }

        public MainPage()
        {
            this.InitializeComponent();
            var window = (Application.Current as AiVigil.App)!.Window;
            hWnd = WindowNative.GetWindowHandle(window);
            outputDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "VisionGuardOutputs");
            Directory.CreateDirectory(outputDir);
            Status("Ready");
            ScenarioCombo.SelectedIndex = 0;
            FramesList.ItemsSource = frames;
        }

        private void Status(string text)
        {
            StatusText.Text = text;
        }

        private async void OnUploadVideo(object sender, RoutedEventArgs e)
        {
            var picker = new FileOpenPicker();
            InitializeWithWindow.Initialize(picker, hWnd);
            picker.FileTypeFilter.Add(".mp4");
            picker.FileTypeFilter.Add(".avi");
            picker.FileTypeFilter.Add(".mov");
            var file = await picker.PickSingleFileAsync();
            if (file != null)
            {
                videoPath = file.Path;
                SelectedFileText.Text = Path.GetFileName(videoPath);
                Status("Video selected");
            }
        }

        private async void OnUploadRef(object sender, RoutedEventArgs e)
        {
            var picker = new FileOpenPicker();
            InitializeWithWindow.Initialize(picker, hWnd);
            picker.FileTypeFilter.Add(".jpg");
            picker.FileTypeFilter.Add(".jpeg");
            picker.FileTypeFilter.Add(".png");
            var file = await picker.PickSingleFileAsync();
            if (file != null)
            {
                refImagePath = file.Path;
                Status("Reference image selected");
            }
        }

        private void OnScenarioChanged(object sender, SelectionChangedEventArgs e)
        {
            var selected = (ScenarioCombo.SelectedItem as ComboBoxItem)?.Content?.ToString();
            if (selected == "FaceRecognition")
            {
                BtnUploadRef.Visibility = Visibility.Visible;
            }
            else
            {
                BtnUploadRef.Visibility = Visibility.Collapsed;
            }
        }

        private void OnRun(object sender, RoutedEventArgs e)
        {
            var selected = (ScenarioCombo.SelectedItem as ComboBoxItem)!.Content?.ToString();
            if (string.IsNullOrEmpty(videoPath))
            {
                Status("Select a video");
                return;
            }
            Status("Ready to execute");
        }

        private void LoadImage(string path)
        {
            try
            {
                if (File.Exists(path))
                {
                    var bmp = new BitmapImage();
                    using (var fs = File.OpenRead(path))
                    using (var ms = new MemoryStream())
                    {
                        fs.CopyTo(ms);
                        ms.Position = 0;
                        bmp.SetSource(ms.AsRandomAccessStream());
                    }
                    PreviewImage.Source = bmp;
                }
            }
            catch { }
        }

        private async void OnExecute(object sender, RoutedEventArgs e)
        {
            BtnExecute.IsEnabled = false;
            var selected = (ScenarioCombo.SelectedItem as ComboBoxItem)!.Content?.ToString();
            var outDir = Path.Combine(outputDir, "run_" + DateTime.Now.ToString("yyyyMMdd_HHmmss"));
            Directory.CreateDirectory(outDir);
            lastRunDir = outDir;
            Status($"Output: {outDir}");
            try { ProgressExec.Visibility = Visibility.Visible; ProgressExec.Value = 0; ExecElapsedText.Text = ""; } catch {}
            try { execWatch.Reset(); execWatch.Start(); } catch {}
            try { execTimer.Stop(); execTimer.Tick -= ExecTimer_Tick; execTimer.Tick += ExecTimer_Tick; execTimer.Start(); } catch {}

            // Reset UI and Cleanup
            frames.Clear();
            PreviewImage.Source = null;
            GC.Collect();
            GC.WaitForPendingFinalizers();

            // Cleanup previous run artifacts to prevent ghost images
            try
            {
                var baseDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "BoundExe");
                if (Directory.Exists(baseDir))
                {
                    foreach (var name in new[] { "all_frames", "unique_frames", "matched_frames" })
                    {
                        var p = Path.Combine(baseDir, name);
                        if (Directory.Exists(p))
                        {
                            try { Directory.Delete(p, true); } catch { }
                        }
                    }
                }
            }
            catch { }

            bool success = false;
            string stderr = "";
            string stdout = "";

            string? resultPathOverride = null;
            if (selected == "LitterDetection")
            {
                if (string.IsNullOrEmpty(videoPath))
                {
                    Status("Select a video");
                    BtnExecute.IsEnabled = true;
                    return;
                }
                if (!depsEnsured)
                {
                    await InstallPythonDeps();
                    depsEnsured = true;
                }
                var runner = Path.Combine(AppContext.BaseDirectory, "ml", "litter_detection_runner.py");
                var run = await RunPython(runner, outDir, GetLitterArgs(runner, outDir));
                success = run.ok; stderr = run.stderr; stdout = run.stdout;
                resultPathOverride = Path.Combine(outDir, "final_results", "result.json");
            }
            else if (selected == "IntruderDetection")
            {
                if (string.IsNullOrEmpty(videoPath))
                {
                    Status("Select a video");
                    BtnExecute.IsEnabled = true;
                    return;
                }
                if (!depsEnsured)
                {
                    await InstallPythonDeps();
                    depsEnsured = true;
                }
                var runner = Path.Combine(AppContext.BaseDirectory, "ml", "intruder_detection_runner.py");
                string nbPath = null;
                var candidates = new[] {
                    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "Litter", "Intruder", "BoundExe", "Intruder_Detection", "Intruder_Detection_13_12_2025.ipynb"),
                    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "Intruder", "Intruder_Detection_13_12_2025.ipynb"),
                    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "BoundExe", "Intruder_Detection_13_12_2025.ipynb"),
                    Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "Intruder_Detection_13_12_2025.ipynb")
                };
                foreach (var p in candidates) if (File.Exists(p)) { nbPath = p; break; }
                if (nbPath == null) nbPath = candidates[0];

                var run = await RunPython(runner, outDir, GetIntruderArgs(runner, outDir, nbPath));
                success = run.ok; stderr = run.stderr; stdout = run.stdout;
                resultPathOverride = Path.Combine(outDir, "recursive_output", "person_events.json");
            }
            else if (selected == "FaceRecognition")
            {
                if (string.IsNullOrEmpty(videoPath) || string.IsNullOrEmpty(refImagePath))
                {
                    Status("Select video & ref image");
                    BtnExecute.IsEnabled = true;
                    return;
                }
                if (!depsEnsured)
                {
                    await InstallPythonDeps();
                    depsEnsured = true;
                }
                var runner = Path.Combine(AppContext.BaseDirectory, "ml", "face_recognition_runner.py");
                string nbPath = null;
                var candidates = new[] {
                    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "Litter", "Intruder", "BoundExe", "Face_Recognization", "face_recognition_13.ipynb"),
                    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "Face_Recognization", "face_recognition_13.ipynb"),
                    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "BoundExe", "Face_Recognization", "face_recognition_13.ipynb"),
                    Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "Face_Recognization", "face_recognition_13.ipynb")
                };
                foreach (var p in candidates) if (File.Exists(p)) { nbPath = p; break; }
                if (nbPath == null) nbPath = candidates[0];

                var run = await RunPython(runner, outDir, GetFaceArgs(runner, outDir, nbPath));
                success = run.ok; stderr = run.stderr; stdout = run.stdout;
                resultPathOverride = Path.Combine(outDir, "person_events.json");
            }

            if (!success)
            {
                try { File.WriteAllText(Path.Combine(outDir, "error.txt"), stderr); } catch { }
                Status("Execution failed");
                try { execTimer.Stop(); } catch {}
                BtnExecute.IsEnabled = true;
                return;
            }
            try { File.WriteAllText(Path.Combine(outDir, "run.log"), stdout + "\n" + stderr); } catch {}

            var resultPath = resultPathOverride ?? Path.Combine(outDir, "results.json");
            if (!File.Exists(resultPath))
            {
                Status("No results");
                BtnExecute.IsEnabled = true;
                return;
            }
            using var fs = File.OpenRead(resultPath);
            var doc = JsonDocument.Parse(fs);
            frames.Clear();

            if (selected == "IntruderDetection")
            {
                try
                {
                    var events = doc.RootElement.EnumerateArray().ToList();
                    var framesDir = Path.Combine(outDir, "recursive_output", "person_frames");
                    if (Directory.Exists(framesDir))
                    {
                        var frameFiles = Directory.GetFiles(framesDir, "*.jpg")
                                                .OrderBy(f => f)
                                                .ToList();

                        for (int i = 0; i < Math.Min(events.Count, frameFiles.Count); i++)
                        {
                            var ev = events[i];
                            var ts = ev.GetProperty("timestamp").GetString();
                            int count = 0;
                            try { count = ev.GetProperty("person_count").GetInt32(); } catch { }
                            var framePath = frameFiles[i];
                            frames.Add(new FrameItem { Timestamp = ts, Path = framePath, FileName = Path.GetFileName(framePath), Count = count });
                        }
                    }
                }
                catch (Exception ex)
                {
                    Debug.WriteLine($"Error parsing intruder results: {ex.Message}");
                }
            }
            else if (selected == "FaceRecognition")
            {
                try
                {
                    var events = doc.RootElement.ValueKind == JsonValueKind.Array ? doc.RootElement.EnumerateArray().ToList() : new List<JsonElement>();
                    var framesDir = Path.Combine(outDir, "matched_frames");

                    if (Directory.Exists(framesDir))
                    {
                        var frameFiles = Directory.GetFiles(framesDir, "*.jpg").OrderBy(f => f).ToList();

                        if (events.Count == 0 && frameFiles.Count > 0)
                        {
                            foreach (var f in frameFiles)
                            {
                                frames.Add(new FrameItem { Timestamp = "Unknown", Path = f, FileName = Path.GetFileName(f), Count = 1 });
                            }
                        }
                        else
                        {
                            for (int i = 0; i < Math.Min(events.Count, frameFiles.Count); i++)
                            {
                                var ev = events[i];
                                string ts = "";
                                try { ts = ev.GetProperty("timestamp").GetString() ?? ""; } catch { }
                                var framePath = frameFiles[i];
                                frames.Add(new FrameItem { Timestamp = ts, Path = framePath, FileName = Path.GetFileName(framePath), Count = 1 });
                            }
                        }
                    }
                }
                catch (Exception ex)
                {
                     Debug.WriteLine($"Error parsing face results: {ex.Message}");
                }
            }
            else
            {
                if (doc.RootElement.TryGetProperty("events", out var eventsElement) && eventsElement.ValueKind == JsonValueKind.Array)
                {
                    foreach (var ev in eventsElement.EnumerateArray())
                    {
                        var ts = ev.GetProperty("timestamp").GetString();
                        var framePath = ev.GetProperty("frame").GetString();
                        int count = 0;
                        try { count = ev.GetProperty("count").GetInt32(); } catch { }
                        if (selected == "LitterDetection") count = 0;
                        if (ts != null && framePath != null)
                        {
                            frames.Add(new FrameItem { Timestamp = ts, Path = framePath, FileName = Path.GetFileName(framePath), Count = count });
                        }
                    }
                }
            }
            Status("Done");
            try { ProgressExec.Visibility = Visibility.Collapsed; } catch {}
            try { execWatch.Stop(); ExecElapsedText.Text = execWatch.Elapsed.ToString(@"hh\:mm\:ss"); execTimer.Stop(); } catch {}
            BtnExecute.IsEnabled = true;
        }

        private void ExecTimer_Tick(object? sender, object e)
        {
            try { ExecElapsedText.Text = execWatch.Elapsed.ToString(@"hh\:mm\:ss"); } catch {}
        }

        private async System.Threading.Tasks.Task<(bool ok, string stdout, string stderr)> RunPython(string script, string outDir, string? overrideArgs = null)
        {
            Status("Processing...");
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = GetPythonCommand(),
                    Arguments = overrideArgs ?? "",
                    UseShellExecute = false,
                    RedirectStandardError = true,
                    RedirectStandardOutput = true,
                    CreateNoWindow = true,
                };
                var p = new Process { StartInfo = psi };
                var sbOut = new System.Text.StringBuilder();
                var sbErr = new System.Text.StringBuilder();
                p.OutputDataReceived += (s, e) =>
                {
                    if (string.IsNullOrEmpty(e.Data)) return;
                    sbOut.AppendLine(e.Data);
                    if (e.Data.StartsWith("PROGRESS"))
                    {
                        var parts = e.Data.Split(' ');
                        if (parts.Length >= 2 && int.TryParse(parts[1], out var pct))
                        {
                            DispatcherQueue.TryEnqueue(() => { Status($"Executing... {pct}%"); try { ProgressExec.Value = pct; } catch {} try { ExecElapsedText.Text = execWatch.Elapsed.ToString(@"hh\:mm\:ss"); } catch {} });
                        }
                    }
                    else if (e.Data.StartsWith("EVENT "))
                    {
                        var payload = e.Data.Substring(6);
                        var parts = payload.Split('|');
                        if (parts.Length >= 2)
                        {
                            var framePath = parts[0];
                            var ts = parts[1];
                            int count = 0;
                            if (parts.Length >= 3) int.TryParse(parts[2], out count);
                            DispatcherQueue.TryEnqueue(() =>
                            {
                                var sel = (ScenarioCombo.SelectedItem as ComboBoxItem)?.Content?.ToString();
                                if (sel == "LitterDetection") count = 0;
                                frames.Add(new FrameItem { Timestamp = ts, Path = framePath, FileName = System.IO.Path.GetFileName(framePath), Count = count });
                                try
                                {
                                    // LoadImage(framePath) // Optional: If we want live preview update (User said "preview is only shown when i click")
                                    // The user previously complained about preview updating automatically. 
                                    // "preview is only shown when i click on that perticular image name"
                                    // So I should NOT call LoadImage here.
                                    // But I should check if I left any preview update code.
                                    // In the OLD code (visible in previous Read), there WAS:
                                    // if (File.Exists(framePath)) { ... PreviewImage.Source = bmp; }
                                    // I must REMOVE this block as per user request.
                                }
                                catch { }
                            });
                        }
                    }
                };
                p.ErrorDataReceived += (s, e) => { if (!string.IsNullOrEmpty(e.Data)) sbErr.AppendLine(e.Data); };
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                await System.Threading.Tasks.Task.Run(() => p.WaitForExit());
                var stdout = sbOut.ToString();
                var stderr = sbErr.ToString();
                if (p.ExitCode != 0)
                {
                    Debug.WriteLine(stderr);
                    return (false, stdout, stderr);
                }
                return (true, stdout, stderr);
            }
            catch (Exception ex)
            {
                return (false, "", ex.Message);
            }
        }

        private async System.Threading.Tasks.Task InstallPythonDeps()
        {
            Status("Checking dependencies...");
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = GetPythonCommand(),
                    Arguments = GetPythonInstallArgs(),
                    UseShellExecute = false,
                    RedirectStandardError = true,
                    RedirectStandardOutput = true,
                    CreateNoWindow = true,
                };
                var p = Process.Start(psi)!;
                await p.StandardOutput.ReadToEndAsync();
                await p.StandardError.ReadToEndAsync();
                p.WaitForExit();
            }
            catch { }
            Status("Dependencies ready");
        }

        private void OnOpenOutput(object sender, RoutedEventArgs e)
        {
            var dir = lastRunDir ?? outputDir;
            Process.Start(new ProcessStartInfo
            {
                FileName = dir,
                UseShellExecute = true
            });
        }

        private void OnClear(object sender, RoutedEventArgs e)
        {
            frames.Clear();
            PreviewImage.Source = null;
            videoPath = null;
            SelectedFileText.Text = "";
            ExecElapsedText.Text = "";
            ProgressExec.Value = 0;
            ProgressExec.Visibility = Visibility.Collapsed;
            ScenarioCombo.SelectedIndex = 0;
            Status("Ready");
            GC.Collect();
            GC.WaitForPendingFinalizers();

            try
            {
                if (Directory.Exists(outputDir))
                {
                    foreach (var dir in Directory.GetDirectories(outputDir))
                    {
                        try { Directory.Delete(dir, true); } catch { }
                    }
                    foreach (var file in Directory.GetFiles(outputDir))
                    {
                        try { File.Delete(file); } catch { }
                    }
                }
                try
                {
                    var baseDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop), "BoundExe");
                    if (!Directory.Exists(baseDir))
                    {
                        // Fallback for different environment structures if needed, though Desktop/BoundExe is standard here
                        var alt = Path.Combine(Path.GetDirectoryName(Environment.GetFolderPath(Environment.SpecialFolder.Desktop))!, "Desktop", "BoundExe");
                        if (Directory.Exists(alt)) baseDir = alt;
                    }

                    if (Directory.Exists(baseDir))
                    {
                        foreach (var name in new[] { "all_frames", "unique_frames", "matched_frames" })
                        {
                            var p = Path.Combine(baseDir, name);
                            if (Directory.Exists(p))
                            {
                                try { Directory.Delete(p, true); } catch { }
                            }
                        }
                        foreach (var name in new[] { "error.txt", "executed.ipynb", "run.log" })
                        {
                            var p = Path.Combine(baseDir, name);
                            if (File.Exists(p))
                            {
                                try { File.Delete(p); } catch { }
                            }
                        }
                    }
                }
                catch { }
                lastRunDir = null;
            }
            catch { }
        }

        private void OnFrameSelected(object sender, SelectionChangedEventArgs e)
        {
            var item = FramesList.SelectedItem as FrameItem;
            if (item == null) return;
            LoadImage(item.Path);
        }

        private string GetPythonCommand()
        {
            foreach (var cmd in new[] { "py", "python", "python3" })
            {
                try
                {
                    var p = Process.Start(new ProcessStartInfo
                    {
                        FileName = cmd,
                        Arguments = "--version",
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true,
                    });
                    if (p != null)
                    {
                        p.WaitForExit(2000);
                        if (p.ExitCode == 0) return cmd;
                    }
                }
                catch { }
            }
            return "py";
        }

        private string GetIntruderArgs(string script, string outDir, string nbPath)
        {
            // Try to find config.json in the same folder as the notebook
            var configPath = Path.Combine(Path.GetDirectoryName(nbPath), "config.json");
            if (!File.Exists(configPath))
            {
                // Fallback locations
                configPath = System.IO.Path.Combine(System.IO.Path.GetDirectoryName(Environment.GetFolderPath(Environment.SpecialFolder.Desktop))!, "Desktop", "BoundExe", "config.json");
            }
            return $"\"{script}\" --video \"{videoPath}\" --output_dir \"{outDir}\" --config \"{configPath}\" --notebook \"{nbPath}\"";
        }

        private string GetPythonInstallArgs()
        {
            return "-m pip install --upgrade pip \"numpy<2.0.0\" \"matplotlib<3.10.0\" \"opencv-python<4.10\" \"opencv-python-headless<4.10\" ultralytics jupyter nbconvert nbformat nbclient pandas onnxruntime insightface imagehash";
        }

        private string GetLitterArgs(string script, string outDir)
        {
            var configPath = System.IO.Path.Combine(System.IO.Path.GetDirectoryName(Environment.GetFolderPath(Environment.SpecialFolder.Desktop))!, "Desktop", "Litter", "config.json");
            if (!File.Exists(configPath)) configPath = System.IO.Path.Combine("c:\\Users\\LocalUser\\Desktop\\Litter", "config.json");
            
            var modelPath = Path.Combine(AppContext.BaseDirectory, "ml", "litter.pt");
            
            return $"\"{script}\" --video \"{videoPath}\" --output_dir \"{outDir}\" --config \"{configPath}\" --model \"{modelPath}\"";
        }

        private string GetFaceArgs(string script, string outDir, string nbPath)
        {
            var configPath = Path.Combine(Path.GetDirectoryName(nbPath) ?? "", "config.json");
            if (!File.Exists(configPath))
            {
                 configPath = System.IO.Path.Combine(System.IO.Path.GetDirectoryName(Environment.GetFolderPath(Environment.SpecialFolder.Desktop))!, "Desktop", "BoundExe", "config.json");
            }
            return $"\"{script}\" --video \"{videoPath}\" --ref_image \"{refImagePath}\" --output_dir \"{outDir}\" --config \"{configPath}\" --notebook \"{nbPath}\"";
        }
    }
}
