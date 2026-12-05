# Release'e yuklenen dosyalarin ilerlemesini canli gosterir.
#
# NEDEN AYRI BETIK: GitHub bir varligi ancak yukleme TAMAMEN bittikten
# sonra listeliyor, yani dosya icindeki ilerleme disaridan gorulemiyor.
# Bu yuzden ilerleme PARCA bazinda olculuyor: tamamlanan parcalarin
# baytlari kesin, yuklenmekte olan parca icin gecen sure gosteriliyor.
#
# Kullanim (PowerShell):
#     .\scripts\yukleme_takip.ps1
#     .\scripts\yukleme_takip.ps1 -Saniye 5

param(
    [int]$Saniye = 10,
    [string]$Repo = "iclalbulbul/VOLA",
    [string]$ReleaseId = "384179465"
)

# Beklenen dosyalar ve boyutlari (bayt)
$Beklenen = [ordered]@{
    "VOLA-CPU-win64.zip"            = 799055357
    "VOLA-GPU-win64.zip.001"        = 1572864000
    "VOLA-GPU-win64.zip.002"        = 1572864000
    "VOLA-GPU-win64.zip.003"        = 291075557
    "VOLA-GPU-win64_BIRLESTIR.bat"  = 1159
    "VOLA-GPU-win64.zip.sha256.txt" = 86
}
$ToplamBayt = ($Beklenen.Values | Measure-Object -Sum).Sum
$Baslangic = Get-Date

Write-Host ""
Write-Host "  VOLA release yukleme takibi  (durdurmak icin Ctrl+C)" -ForegroundColor Cyan
Write-Host "  toplam hedef: $([math]::Round($ToplamBayt/1GB, 2)) GB"
Write-Host ""

while ($true) {
    try {
        $ham = & gh api "repos/$Repo/releases/$ReleaseId/assets" 2>$null
        $varliklar = $ham | ConvertFrom-Json
    } catch {
        Write-Host "  (API'ye ulasilamadi, tekrar denenecek)" -ForegroundColor DarkYellow
        Start-Sleep -Seconds $Saniye
        continue
    }

    $yuklenen = 0
    $satirlar = @()
    foreach ($ad in $Beklenen.Keys) {
        $v = $varliklar | Where-Object { $_.name -eq $ad }
        $hedef = $Beklenen[$ad]
        if ($v) {
            $yuklenen += $v.size
            $isaret = "TAMAM"
            $renk = "Green"
        } else {
            $isaret = "bekliyor"
            $renk = "DarkGray"
        }
        $satirlar += [pscustomobject]@{
            Ad = $ad; Durum = $isaret; Renk = $renk
            Boyut = "{0,8:N2} GB" -f ($hedef / 1GB)
        }
    }

    $yuzde = [math]::Round($yuklenen / $ToplamBayt * 100, 1)
    $gecen = (Get-Date) - $Baslangic
    $dolu = [math]::Floor($yuzde / 2.5)
    $cubuk = ("#" * $dolu).PadRight(40, ".")

    Clear-Host
    Write-Host ""
    Write-Host "  VOLA release yukleme takibi" -ForegroundColor Cyan
    Write-Host "  $(Get-Date -Format 'HH:mm:ss')   gecen sure: $($gecen.ToString('hh\:mm\:ss'))"
    Write-Host ""
    foreach ($s in $satirlar) {
        Write-Host ("    {0,-32} {1} " -f $s.Ad, $s.Boyut) -NoNewline
        Write-Host $s.Durum -ForegroundColor $s.Renk
    }
    Write-Host ""
    Write-Host ("    [{0}]  %{1}" -f $cubuk, $yuzde) -ForegroundColor Yellow
    Write-Host ("    {0:N2} / {1:N2} GB" -f ($yuklenen / 1GB), ($ToplamBayt / 1GB))
    Write-Host ""

    if ($yuklenen -ge $ToplamBayt) {
        Write-Host "  TUM DOSYALAR YUKLENDI." -ForegroundColor Green
        Write-Host ""
        break
    }
    Start-Sleep -Seconds $Saniye
}
