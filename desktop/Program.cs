using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;
using System.Drawing;

namespace AlveoPlaneDesktop {
    public class MainForm : Form {
        TextBox root = new TextBox(), python = new TextBox(), image = new TextBox(), output = new TextBox(), log = new TextBox();
        ComboBox device = new ComboBox();
        Button run = new Button();
        public MainForm() {
            Text = "AlveoPlane | CBCT Research"; Width = 850; Height = 570;
            StartPosition = FormStartPosition.CenterScreen;
            var grid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 3, RowCount = 8, Padding = new Padding(14) };
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 115));
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 85));
            for(int i=0;i<7;i++) grid.RowStyles.Add(new RowStyle(SizeType.Absolute, 38));
            grid.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            Controls.Add(grid);
            var title = new Label { Text="Research use only. Expert review is required.", Dock=DockStyle.Fill, TextAlign=ContentAlignment.MiddleLeft };
            grid.Controls.Add(title,0,0); grid.SetColumnSpan(title,3);
            root.Text = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, ".."));
            python.Text = File.Exists(Path.Combine(root.Text,".venv","Scripts","python.exe")) ? Path.Combine(root.Text,".venv","Scripts","python.exe") : "python.exe";
            AddField(grid,1,"Repository",root,delegate { using(var d=new FolderBrowserDialog()) if(d.ShowDialog()==DialogResult.OK) root.Text=d.SelectedPath; });
            AddField(grid,2,"Python",python,delegate { using(var d=new OpenFileDialog()) { d.Filter="Python executable|*.exe"; if(d.ShowDialog()==DialogResult.OK) python.Text=d.FileName; } });
            AddField(grid,3,"CBCT volume",image,delegate { using(var d=new OpenFileDialog()) { d.Filter="CBCT volumes|*.nii;*.nii.gz;*.nrrd|All files|*.*"; if(d.ShowDialog()==DialogResult.OK) { image.Text=d.FileName; if(output.Text=="") output.Text=Path.Combine(Path.GetDirectoryName(d.FileName),Path.GetFileNameWithoutExtension(d.FileName)+"_predictions.json"); } } });
            AddField(grid,4,"Output JSON",output,delegate { using(var d=new SaveFileDialog()) { d.Filter="JSON|*.json"; d.OverwritePrompt=false; if(d.ShowDialog()==DialogResult.OK) output.Text=d.FileName; } });
            grid.Controls.Add(new Label {Text="Device", Dock=DockStyle.Fill, TextAlign=ContentAlignment.MiddleLeft},0,5);
            device.DropDownStyle=ComboBoxStyle.DropDownList; device.Items.AddRange(new object[]{"cpu","cuda:0","cuda:1"}); device.SelectedIndex=0; device.Dock=DockStyle.Fill; grid.Controls.Add(device,1,5);
            run.Text="Run inference"; run.Dock=DockStyle.Fill; run.Click+=StartInference; grid.Controls.Add(run,1,6);
            var openSlicer = new Button {Text="Slicer", Dock=DockStyle.Fill}; openSlicer.Click+=OpenSlicer; grid.Controls.Add(openSlicer,2,6);
            log.Multiline=true; log.ReadOnly=true; log.ScrollBars=ScrollBars.Vertical; log.Dock=DockStyle.Fill; grid.Controls.Add(log,0,7); grid.SetColumnSpan(log,3);
        }
        static void AddField(TableLayoutPanel grid,int row,string label,TextBox box,Action browse) {
            grid.Controls.Add(new Label { Text=label, Dock=DockStyle.Fill, TextAlign=ContentAlignment.MiddleLeft },0,row);
            box.Dock=DockStyle.Fill; grid.Controls.Add(box,1,row);
            var b=new Button { Text="Browse", Dock=DockStyle.Fill }; b.Click+=delegate { browse(); }; grid.Controls.Add(b,2,row);
        }
        // Quote Windows command-line arguments, including trailing backslashes.
        static string Quote(string value) {
            var b=new StringBuilder("\""); int slashes=0;
            foreach(char c in value) {
                if(c=='\\') { slashes++; continue; }
                if(c=='"') { b.Append('\\',slashes*2+1); b.Append('"'); }
                else { b.Append('\\',slashes); b.Append(c); }
                slashes=0;
            }
            b.Append('\\',slashes*2); b.Append('"'); return b.ToString();
        }
        void Append(string line) {
            if(IsDisposed || !IsHandleCreated) return;
            BeginInvoke((Action)delegate { if(!IsDisposed) log.AppendText(line+Environment.NewLine); });
        }
        void StartInference(object sender,EventArgs e) {
            try {
                string script=Path.Combine(root.Text,"model","run_integrated.py");
                if(!File.Exists(script) || !File.Exists(image.Text) || String.IsNullOrWhiteSpace(output.Text) || File.Exists(output.Text))
                    throw new InvalidOperationException("Select a valid repository and CBCT, and a new output file.");
                var info=new ProcessStartInfo { FileName=python.Text, WorkingDirectory=root.Text,
                    Arguments=Quote(script)+" --image "+Quote(image.Text)+" --output-json "+Quote(output.Text)+" --device "+Quote(device.SelectedItem.ToString()),
                    UseShellExecute=false, CreateNoWindow=true, RedirectStandardOutput=true, RedirectStandardError=true };
                info.EnvironmentVariables["PYTHONUTF8"]="1";
                var p=new Process { StartInfo=info, EnableRaisingEvents=true };
                p.OutputDataReceived+=delegate(object s,DataReceivedEventArgs a) { if(a.Data!=null) Append(a.Data); };
                p.ErrorDataReceived+=delegate(object s,DataReceivedEventArgs a) { if(a.Data!=null) Append(a.Data); };
                p.Exited+=delegate { int code=p.ExitCode; Append("Process exit code: "+code); if(!IsDisposed && IsHandleCreated) BeginInvoke((Action)delegate { run.Enabled=true; }); };
                log.Clear(); run.Enabled=false; p.Start(); p.BeginOutputReadLine(); p.BeginErrorReadLine();
            } catch(Exception ex) { run.Enabled=true; MessageBox.Show(ex.Message,"AlveoPlane"); }
        }
        void OpenSlicer(object sender,EventArgs e) {
            try {
                string slicer = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Slicer 5.10.0", "Slicer.exe");
                if(!File.Exists(slicer)) {
                    using(var dialog = new OpenFileDialog()) {
                        dialog.Title="Select Slicer.exe"; dialog.Filter="Slicer executable|Slicer.exe";
                        if(dialog.ShowDialog()!=DialogResult.OK) return;
                        slicer=dialog.FileName;
                    }
                }
                string module=Path.Combine(root.Text,"slicer");
                string startup=Path.Combine(module,"auto_open.py");
                if(!File.Exists(startup) || !File.Exists(Path.Combine(module,"AlveoPlaneReview.py")))
                    throw new InvalidOperationException("Select the packaged repository with its slicer folder.");
                var info=new ProcessStartInfo { FileName=slicer, WorkingDirectory=root.Text,
                    Arguments="--no-splash --additional-module-paths "+Quote(module)+" --python-script "+Quote(startup),
                    UseShellExecute=false };
                if(File.Exists(image.Text)) info.EnvironmentVariables["ALVEOPLANE_REVIEW_IMAGE"]=image.Text;
                if(File.Exists(output.Text)) info.EnvironmentVariables["ALVEOPLANE_REVIEW_JSON"]=output.Text;
                Process.Start(info);
            } catch(Exception ex) { MessageBox.Show(ex.Message,"Slicer integration"); }
        }
    }
    static class Program {
        [STAThread] static void Main() { Application.EnableVisualStyles(); Application.SetCompatibleTextRenderingDefault(false); Application.Run(new MainForm()); }
    }
}
