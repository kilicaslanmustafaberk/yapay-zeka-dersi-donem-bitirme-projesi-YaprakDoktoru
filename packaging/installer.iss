; Inno Setup recipe for the Windows installer (step 8.3).
;
; 1. Build the app folder (see packaging\yaprak_doktoru.spec):
;      .venv-app\Scripts\python.exe -m PyInstaller --noconfirm --clean --distpath dist --workpath build\onedir packaging\yaprak_doktoru.spec -- --onedir
; 2. Make the installer (Inno Setup 6, https://jrsoftware.org):
;      ISCC.exe /DAppVersion=1.1.0 packaging\installer.iss
; Result: dist\YaprakDoktoru-1.1.0-Setup.exe
;
; What the installer does: copies the app folder to
; %LOCALAPPDATA%\Programs\Yaprak Doktoru (no administrator rights needed), adds a
; Start menu shortcut and, if the user keeps the box ticked, a desktop shortcut, and
; registers an uninstaller (Settings > Apps). The language picked on the first page
; (Turkish or English) is written to YaprakDoktoru.ini next to the program; the app
; reads it to open in that language. The app itself writes no files, so
; uninstalling leaves nothing behind.

#ifndef AppVersion
  #define AppVersion "1.1.0"
#endif
#define AppName "Yaprak Doktoru"
#define AppExe "YaprakDoktoru.exe"
#define AppUrl "https://github.com/kilicaslanmustafaberk/yapay-zeka-dersi-donem-bitirme-projesi-YaprakDoktoru"

[Setup]
; AppId identifies the app for updates and uninstalling: never change it.
AppId={{401C3323-740C-4D56-BBAF-F17A080F5287}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Mustafa Berk Kılıçaslan, Efe Bafralı
AppPublisherURL={#AppUrl}
AppSupportURL={#AppUrl}/issues
AppUpdatesURL={#AppUrl}/releases
AppCopyright=Kod: MIT lisansı. Modeller: CC BY-SA 3.0
VersionInfoVersion={#AppVersion}
VersionInfoDescription={#AppName} Setup
; per-user install: no administrator rights, no UAC prompt
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SetupIconFile=..\app\assets\icon.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=YaprakDoktoru-{#AppVersion}-Setup
CloseApplications=yes

[Languages]
; each language has its own information page (shown before the install folder is chosen)
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"; InfoBeforeFile: "installer_info_tr.txt"
Name: "english"; MessagesFile: "compiler:Default.isl"; InfoBeforeFile: "installer_info_en.txt"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\YaprakDoktoru\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion

[INI]
; the app opens in the language picked on the installer's first page (app/yaprak_doktoru/i18n.py)
Filename: "{app}\YaprakDoktoru.ini"; Section: "Settings"; Key: "Language"; String: "tr"; Languages: turkish
Filename: "{app}\YaprakDoktoru.ini"; Section: "Settings"; Key: "Language"; String: "en"; Languages: english

[UninstallDelete]
Type: files; Name: "{app}\YaprakDoktoru.ini"

[Icons]
; AppUserModelID matches the one the app sets, so Windows groups the window under this shortcut
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "YaprakDoktoru.App"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "YaprakDoktoru.App"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
