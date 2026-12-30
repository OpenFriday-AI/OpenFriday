; ==============================================================================
; OpenFriday AI Assistant — Windows Inno Setup 6 Installer Script
; ==============================================================================
; Build via:
;   iscc /DMyAppVersion=0.4.5 packaging\windows\openfriday.iss
; ==============================================================================

#ifndef MyAppVersion
  #define MyAppVersion "0.4.5"
#endif

#define MyAppName "OpenFriday"
#define MyAppPublisher "OpenFriday Contributors"
#define MyAppURL "https://github.com/OpenFriday-AI/OpenFriday"
#define MyAppExeName "Friday.exe"

[Setup]
AppId={{8F5E3B4A-2C91-4E7D-9A15-6B4C2D8E0F12}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist\packages
OutputBaseFilename=OpenFriday-Setup-{#MyAppVersion}-x64
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
UninstallDisplayIcon={app}\{#MyAppExeName}
#ifdef SignToolCommand
SignTool=openfriday_signtool
SignedUninstaller=yes
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "checkperms"; Description: "Check Windows Microphone & runtime permissions after setup"; GroupDescription: "Permissions:"

[Files]
Source: "..\..\Interface\dist\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\scripts\download_models.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\..\scripts\install_llama_cpp.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\..\scripts\check_permissions.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\..\friday_harness\os_permissions.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{#MyAppName} Permission Check"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--check-permissions"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Parameters: "--check-permissions --open-settings"; Description: "Verify Windows Microphone & runtime permissions"; Flags: nowait postinstall skipifsilent; Tasks: checkperms
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssDone) and IsAdminInstallMode then
  begin
    // Inform users that mutable model weights, llama-server, and logs stay writable
    // in each user's %LOCALAPPDATA%\OpenFriday directory (never inside Program Files).
    if not WizardSilent then
      Log('All-users install completed: mutable data will be stored per-user under %LOCALAPPDATA%\OpenFriday.');
  end;
end;
