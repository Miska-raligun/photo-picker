param([switch]$SmokeTest)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location "$PSScriptRoot/../.."
$dest = "$PWD/staging/photo-pick"
$version = (Select-String -Path Cargo.toml -Pattern '^version\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
if (!(Test-Path "$dest/photo-pick-server.exe") -or @(Get-ChildItem "$dest/models/*.onnx").Count -lt 3) {
    throw 'Stage the Windows server and verified models first'
}
# Build the aperture mark locally so shortcuts, taskbar and setup share one icon.
Add-Type -AssemblyName System.Drawing
$bmp = [Drawing.Bitmap]::new(128,128)
$g = [Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = 'AntiAlias'
$g.Clear([Drawing.Color]::FromArgb(26,32,39))
$g.TranslateTransform(64,64)
$pen = [Drawing.Pen]::new([Drawing.Color]::FromArgb(248,164,85),7)
$g.DrawEllipse($pen,-50,-50,100,100)
1..6 | ForEach-Object { $g.DrawLine($pen,-46,-18,11,-18); $g.RotateTransform(60) }
$icon = [Drawing.Icon]::FromHandle($bmp.GetHicon())
$stream = [IO.File]::Create("$PSScriptRoot/PhotoPick.ico")
$icon.Save($stream)
$stream.Dispose()

Get-ChildItem target/release,target/release/build -Filter '*.dll' | Copy-Item -Destination $dest -Force
Invoke-WebRequest 'https://go.microsoft.com/fwlink/p/?LinkId=2124703' -OutFile staging/WebViewSetup.exe
$sig = Get-AuthenticodeSignature staging/WebViewSetup.exe
if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Microsoft Corporation') { throw 'Invalid WebView2 bootstrapper' }
$compiler = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (!(Test-Path $compiler)) { choco install innosetup -y --no-progress }
& $compiler "/DAppVersion=$version" packaging/windows/installer.iss
& $compiler "/DAppVersion=$version" "/DModels=1" packaging/windows/installer.iss
$file = Get-Item "staging/PhotoPick-Lite-$version-x64.exe"
$models = Get-Item "staging/PhotoPick-Models-$version-x64.exe"
Write-Host "Lite bytes $($file.Length), bundled bytes $($models.Length)"
"$( (Get-FileHash $models).Hash )  $($models.Name)" | Set-Content "$models.sha256" -Encoding ascii
"$( (Get-FileHash $file).Hash )  $($file.Name)" | Set-Content "$file.sha256" -Encoding ascii
if ($SmokeTest) {
    $dir = "$env:TEMP\PhotoPickTest"
    $setup = Start-Process $file.FullName -ArgumentList "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR=`"$dir`"" -Wait -PassThru
    if ($setup.ExitCode -ne 0) { throw "Setup failed: $($setup.ExitCode)" }
    if (Test-Path "$dir/models/*.onnx") { throw 'Unexpected bundled model in Lite' }
    if (Test-Path "$dir/coreclr.dll") { throw 'Unexpected .NET runtime' }
    $env:PHOTO_PICK_SMOKE = "1"
    # Verify the model endpoint against staged files without using the network.
    $env:PHOTO_PICK_MODELS_DIR = (Resolve-Path "$dest/models").Path
    $app = Start-Process "$dir/photo-pick-server.exe" -PassThru
    try {
        for ($n=0; $n -lt 60; $n++) {
            Start-Sleep 1
            $app.Refresh()
            if ($app.HasExited -or $app.MainWindowTitle -eq 'PhotoPick - Ready') { break }
        }
        if ($app.MainWindowTitle -ne 'PhotoPick - Ready') { throw 'WebView did not render or connect to API' }
        Invoke-RestMethod http://127.0.0.1:27777/api/health
        if ($app.HasExited) { throw 'Host exited early' }
    } finally {
        Remove-Item Env:PHOTO_PICK_MODELS_DIR
        $null = $app.CloseMainWindow()
        if (!$app.WaitForExit(15000)) { $app.Kill($true); throw 'App did not close cleanly' }
    }
    if (Get-Process photo-pick-server -ErrorAction SilentlyContinue) { throw 'Orphaned service' }
    # Upgrade in place, retaining the path used by MCP.
    $setup = Start-Process $models.FullName -ArgumentList "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR=`"$dir`"" -Wait -PassThru
    if ($setup.ExitCode -ne 0 -or @(Get-ChildItem "$dir/models/*.onnx").Count -ne 3) { throw 'Model bundle upgrade failed' }
    # Exercise the installed binary in MCP mode, without an open desktop.
    $env:PHOTO_PICK_MCP_ROOTS = Join-Path $env:TEMP 'PhotoPickFixture'
    New-Item -ItemType Directory -Force $env:PHOTO_PICK_MCP_ROOTS | Out-Null
    $fixture = Join-Path $env:PHOTO_PICK_MCP_ROOTS 'test.jpg'
    $bmp.Save($fixture, [Drawing.Imaging.ImageFormat]::Jpeg)
    $frames = @(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"smoke","version":"1"}}}'
        '{"jsonrpc":"2.0","method":"notifications/initialized"}'
        '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
        (@{jsonrpc='2.0'; id=3; method='tools/call'; params=@{name='score_photos'; arguments=@{paths=@($fixture)}}} | ConvertTo-Json -Depth 6 -Compress)
    )
    $responses = @($frames | & "$dir/photo-pick-server.exe" mcp | ForEach-Object { ConvertFrom-Json -InputObject $_ })
    $data = $responses[2].result.structuredContent
    if ($responses.Count -ne 3 -or $data.photos[0].status -ne 'scored' -or $data.stage_b_groups -ne 1) {
        throw "MCP score or bundled CLIP failed: $($responses | ConvertTo-Json -Depth 8)"
    }
    Write-Host "MCP received score $($data.photos[0].score)"
    Start-Process "$dir/unins000.exe" -ArgumentList '/VERYSILENT /NORESTART' -Wait
    if (Test-Path "$dir/photo-pick-server.exe") { throw 'Uninstall failed' }
}
