"""Ham yapi adlarini insan okur hale cevirir.

NEDEN AYRI MODUL: bu esleme once yalnizca src/gui/app.py icindeydi ve PDF
raporu ona erisemedigi icin ham adlari basiyordu ("segment_sag_S1", "airway").
Rapor modulu Qt'ye bagimli olmamali, bu yuzden esleme notr bir yere alindi;
app.py de buradan iceri aliyor.
"""

YAPI_GORUNEN_AD = {
    "lung_upper_lobe_right": "Sağ üst lob",
    "lung_middle_lobe_right": "Sağ orta lob",
    "lung_lower_lobe_right": "Sağ alt lob",
    "lung_upper_lobe_left": "Sol üst lob",
    "lung_lower_lobe_left": "Sol alt lob",
    "airway": "Hava yolu",
    "artery": "Arter",
    "vein": "Ven",
    "tumor": "Tümör",
}


def yapi_gorunen_ad(ad: str) -> str:
    """Ham yapı adını gösterilecek metne çevirir."""
    if ad in YAPI_GORUNEN_AD:
        return YAPI_GORUNEN_AD[ad]
    if ad.startswith("segment_"):
        # segment_sag_S1 -> "Sağ S1", segment_sol_S1_2 -> "Sol S1+2"
        parcalar = ad.split("_", 2)
        if len(parcalar) == 3:
            taraf = "Sağ" if parcalar[1] == "sag" else "Sol"
            return f"{taraf} {parcalar[2].replace('_', '+')}"
    return ad
