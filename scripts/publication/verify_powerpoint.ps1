param([string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path)
$ErrorActionPreference='Stop'
$app=New-Object -ComObject PowerPoint.Application
$app.DisplayAlerts=1
try {
    foreach ($lang in @('KO','EN')) {
        $source=Join-Path $RepoRoot "deliverables/slides/MAS560_Conference_$lang.pptx"
        $qa=Join-Path $RepoRoot "runs/publication/powerpoint_$lang"
        New-Item -ItemType Directory -Force -Path $qa | Out-Null
        $deck=$app.Presentations.Open($source,-1,0,0)
        try {
            $charts=0; $tables=0
            foreach ($slide in $deck.Slides) {
                foreach ($shape in $slide.Shapes) {
                    if ($shape.HasChart -eq -1) {
                        $charts++
                        if ($shape.Chart.ChartData.IsLinked) { throw 'Chart data are externally linked' }
                    }
                    if ($shape.HasTable -eq -1) { $tables++ }
                }
            }
            $slidePdf=Join-Path $RepoRoot "deliverables/slides/MAS560_Conference_$lang.pdf"
            $deck.SaveAs($slidePdf,32)
            Copy-Item -LiteralPath $slidePdf -Destination (Join-Path $qa 'native.pdf') -Force
            $deck.Export($qa,'PNG',1280,720)
            Write-Output "$lang slides=$($deck.Slides.Count) charts=$charts tables=$tables"
        } finally {
            $deck.Close()
            [System.Runtime.InteropServices.Marshal]::ReleaseComObject($deck) | Out-Null
        }
    }
} finally {
    $app.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
}
