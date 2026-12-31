[Setup]
AppId=PhotoPickStudio
AppName=PhotoPick
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\PhotoPick
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
AppMutex=Local\PhotoPickStudio
SetupIconFile=PhotoPick.ico
UninstallDisplayIcon={app}\photo-pick-server.exe
OutputDir=..\..\staging
#ifdef Models
OutputBaseFilename=PhotoPick-Models-{#AppVersion}-x64
#else
OutputBaseFilename=PhotoPick-Lite-{#AppVersion}-x64
#endif
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"
[InstallDelete]
; Only the superseded managed entrypoint. Never delete a model or user folder.
Type: files; Name: "{app}\PhotoPick.exe"
[Files]
Source: "PhotoPick.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\staging\photo-pick\photo-pick-server.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\staging\photo-pick\*.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\..\staging\photo-pick\LICENSES\*"; DestDir: "{app}\LICENSES"; Flags: ignoreversion recursesubdirs
#ifdef Models
Source: "..\..\staging\photo-pick\models\*.onnx"; DestDir: "{app}\models"; Flags: ignoreversion
#endif
Source: "..\..\staging\WebViewSetup.exe"; Flags: dontcopy
[Icons]
Name: "{autoprograms}\PhotoPick"; Filename: "{app}\photo-pick-server.exe"; IconFilename: "{app}\PhotoPick.ico"
Name: "{autodesktop}\PhotoPick"; Filename: "{app}\photo-pick-server.exe"; IconFilename: "{app}\PhotoPick.ico"; Tasks: desktopicon
[Run]
Filename: "{app}\photo-pick-server.exe"; Description: "{cm:LaunchProgram,PhotoPick}"; Flags: postinstall nowait skipifsilent
[Code]
function HasWebView: Boolean;
var
  Names: TArrayOfString;
  I: Integer;
  V, N, Key: String;
  Root: Integer;
  J: Integer;
begin
  Result := False;
  Key := 'Software\Microsoft\EdgeUpdate\Clients';
  for J := 0 to 1 do begin
    if J = 0 then Root := HKLM32 else Root := HKCU;
    if RegGetSubkeyNames(Root, Key, Names) then
      for I := 0 to GetArrayLength(Names)-1 do
        if RegQueryStringValue(Root, Key + '\' + Names[I], 'name', N) and
           (Pos('WebView2', N) > 0) and RegQueryStringValue(Root, Key + '\' + Names[I], 'pv', V)
           and (V <> '') and (V <> '0.0.0.0') then begin
          Result := True;
          Exit;
        end;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var Code: Integer;
begin
  Result := '';
  if not HasWebView then begin
    ExtractTemporaryFile('WebViewSetup.exe');
    if not Exec(ExpandConstant('{tmp}\WebViewSetup.exe'), '/silent /install', '', SW_HIDE, ewWaitUntilTerminated, Code)
      or ((Code <> 0) and not HasWebView) then
      Result := 'Install Microsoft Edge WebView2 Runtime and retry.';
  end;
end;
