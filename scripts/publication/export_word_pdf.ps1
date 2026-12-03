param([string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path)
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    foreach ($language in @('KO', 'EN')) {
      foreach ($kind in @('Report','Speaker_Script')) {
        $folder=if ($kind -eq 'Report') {'reports'} else {'scripts'}
        $source = Join-Path $RepoRoot "deliverables/$folder/MAS560_${kind}_$language.docx"
        $target = Join-Path $RepoRoot "deliverables/$folder/MAS560_${kind}_$language.pdf"
        $document = $word.Documents.Open($source, $false, $true)
        try {
            $document.Fields.Update() | Out-Null
            $document.Repaginate()
            $pages = $document.ComputeStatistics(2)
            $document.ExportAsFixedFormat($target, 17)
            Write-Output "$kind $language pages=$pages PDF=$target"
        } finally {
            $document.Close(0)
            [System.Runtime.InteropServices.Marshal]::ReleaseComObject($document) | Out-Null
        }
      }
    }
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
