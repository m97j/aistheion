<#!
Windows bridge to a dedicated Linux Colab client. Setup does not allocate a VM.
Use -Arguments @('...') for explicit argument arrays; local paths are relative
to the repository, or must be Linux /mnt/... paths when passed to Linux tools.
#>
[CmdletBinding()]
param(
    [ValidateSet('Install','Setup','Status','Login','HfLogin','HfStatus','Cli','Remote')]
    [string]$Mode = 'Status',
    [string]$Distro = 'sensorimotor-colab',
    [string[]]$Arguments = @()
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$clientPython = '/home/smremote/.venvs/colab/bin/python'
$clientCli = '/home/smremote/.venvs/colab/bin/colab'
$known = @((wsl.exe --list --quiet) -replace "`0", '' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($LASTEXITCODE -ne 0) { throw 'WSL is unavailable. Install WSL2 first.' }
if ($Mode -eq 'Install') {
    if ($known -contains $Distro) { Write-Output 'Dedicated distro already exists; use -Mode Setup.'; exit 0 }
    $installLocation = Join-Path $repoRoot 'work\runtime\wsl-colab'
    if (Test-Path -LiteralPath $installLocation) { throw 'Install location exists. Inspect it; this script never deletes it.' }
    & wsl.exe --install Ubuntu-24.04 --name $Distro --location $installLocation --no-launch --version 2
    exit $LASTEXITCODE
}
if ($known -notcontains $Distro) { throw "Distro '$Distro' is absent. Run -Mode Install first." }
$linuxPathOutput = & wsl.exe -d $Distro -u root --exec wslpath -a -u $repoRoot.Replace('\', '/')
if ($LASTEXITCODE -ne 0 -or -not $linuxPathOutput) { throw 'Could not resolve repository path inside WSL.' }
$linuxRepo = $linuxPathOutput.Trim()
if (-not $linuxRepo.StartsWith('/')) { throw 'Unexpected WSL repository path.' }
if ($Mode -eq 'Setup') {
    & wsl.exe -d $Distro -u root --cd $linuxRepo --exec bash scripts/setup_colab_wsl.sh
    exit $LASTEXITCODE
}
$wslArgs = @('-d', $Distro, '-u', 'smremote', '--cd', $linuxRepo, '--exec')
switch ($Mode) {
    'Status' {
        # Purely local: do not trigger OAuth or request a runtime.
        & wsl.exe @wslArgs $clientPython scripts/remote_client_status.py
    }
    'Login' {
        # Paste Google's authorization code into this terminal only.
        & wsl.exe @wslArgs bash -c 'umask 077; exec /home/smremote/.venvs/colab/bin/colab --auth oauth2 sessions'
    }
    'HfLogin' { & wsl.exe @wslArgs $clientPython scripts/hf_client.py login }
    'HfStatus' { & wsl.exe @wslArgs $clientPython scripts/hf_client.py status @Arguments }
    'Cli' {
        if ($Arguments.Count -eq 0) { $Arguments = @('--help') }
        & wsl.exe @wslArgs $clientCli --auth oauth2 @Arguments
    }
    'Remote' {
        & wsl.exe @wslArgs /usr/bin/env PATH=/home/smremote/.venvs/colab/bin:/usr/local/bin:/usr/bin:/bin $clientPython scripts/remote.py @Arguments
    }
}
exit $LASTEXITCODE
