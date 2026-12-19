# ev_building_flexilbility_study
Phd application mini-project
This project compares separate vs joint zone-level optimization.
All Python source.script
Data Source:
Building‑related datasets
1. HK UBEM building GIS dataset (building footprint, floor count, building category)
Zenodo repository: [https://zenodo.org/records/20710499](https://zenodo.org/records/20710499)
2. NREL BuildStock (ResStock / ComStock) building time‑series load data
Public OEDI data‑lake storage:[https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock](https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock)
3. Hong‑Kong sector‑level annual electricity consumption statistics
Official Hong‑Kong government energy‑statistics publication HKEEUD2026.pdf.

EV & traffic datasets
1. Hong‑Kong public EV‑charging‑station metadata (`EV.json`)
Obtained from [DATA.GOV.HK](https://DATA.GOV.HK) (Hong‑Kong open‑data portal).
2. Traffic‑detector measurement files (`rawSpeedVol‑all.xml`, `traffic_speed_volume_occ_info.csv`, 1001 Hourly Variation.xlsx)
Hong‑Kong Transport Department Annual Traffic Census:[https://atc.td.gov.hk/aadt](https://atc.td.gov.hk/aadt)
3. Local Hong‑Kong EV‑charging behavioural report (Prof He)
Internal local research report providing EV‑usage statistical parameters.

Grid & Tariff datasets
1. HK‑Electric 2026 public tariff sheets (energy‑charge & demand‑charge rules)
Official HK‑Electric public tariff documentation.
2. HK‑Electric transmission & distribution system reference document (for synthetic grid topology reference)[https://www.hkelectric.com/documents/en/Video/Documents/Transmission%20and%20Distribution%20System.pdf](https://www.hkelectric.com/documents/en/Video/Documents/Transmission%20and%20Distribution%20System.pdf)
