param([switch]$Pilot, [switch]$PdfOnly)
$ErrorActionPreference = 'Stop'
$dir = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$inputRelative = if ($Pilot) { '.work/pilot.pptx' } else { 'PCN_Course_Presentation.pptx' }
$inputDeck = Join-Path $dir $inputRelative
$target = Join-Path $dir $(if ($Pilot) { '.work/pilot_pages' } else { 'preview' })
New-Item -Path $target -ItemType Directory -Force | Out-Null
$app = [Activator]::CreateInstance([Type]::GetTypeFromProgID('PowerPoint.Application'))
$deck = $app.Presentations.Open($inputDeck,-1,0,0)
try {
    $pdf = if ($Pilot) { Join-Path $target 'pilot.pdf' } else { Join-Path $dir 'PCN_Course_Presentation.pdf' }
    $deck.SaveAs($pdf,32)
    if (-not $PdfOnly) {
        for ($i=1;$i -le $deck.Slides.Count;$i++) {
            $file=Join-Path $target ('Slide_{0:00}.png' -f $i)
            $deck.Slides.Item($i).Export($file,'PNG',2560,1440)
        }
    }
    Write-Output "$($deck.Slides.Count) pages exported in PowerPoint $($app.Version)."
} finally {
    $deck.Close()
}
