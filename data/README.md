# Data directory

This directory contains **no images** in the submitted ZIP. HAM10000 is
downloaded from Harvard Dataverse at setup time and remains subject to its
licence.

## Source and licence

| Field | Value |
|---|---|
| Dataset | HAM10000 ("Human Against Machine with 10000 training images") |
| Publisher | Harvard Dataverse |
| DOI | [10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T) |
| Version inspected | 4.0 (RELEASED) |
| Licence | **CC BY-NC 4.0** — Creative Commons Attribution-NonCommercial 4.0 International Public License |
| Metadata downloaded | 2026-12-08 |
| Image archives | ~2.7 GB total; download started 2026-12-08 (not bundled) |
| Intended use | Non-commercial educational use with attribution |

Licence verification note: the Dataverse record's terms were read directly from
the dataset page/API on 2026-12-08. The *article* linked from the record is
CC BY 4.0, but that does **not** relicense the image files. The record's own
terms are CC BY-NC 4.0. The downloader therefore requires the explicit
`--accept-cc-by-nc` flag.

Attribution: P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset,
a large collection of multi-source dermatoscopic images of common pigmented
skin lesions," *Scientific Data*, vol. 5, 2018, Art. no. 180161.
doi: 10.1038/sdata.2018.161.

## Files expected after download

```
data/raw/ham10000/
├── HAM10000_metadata.tab        # 10,015 rows + header
├── HAM10000_images_part_1.zip   # ~1.37 GB
├── HAM10000_images_part_2.zip   # ~1.30 GB
├── images/                      # extracted, 10,015 .jpg files
├── download_record.json
└── checksums.json
```

`data/processed/metadata_clean.csv`, `data/processed/metadata_summary.json`,
`data/splits/split_manifest.csv` and `data/splits/split_statistics.json` are
generated from the metadata and are intentionally excluded from version
control because they can be rebuilt deterministically.

## Download commands

```bash
# 1. Read the licence, then download metadata + both image archives
python -m src.data.download --accept-cc-by-nc

# 2. Clean metadata
python -m src.data.metadata

# 3. Build the lesion-grouped split and assert zero overlap
python -m src.data.splitting

# 4. Exploratory analysis on the real metadata
python scripts/run_eda.py
```

The downloader stores SHA-256 checksums in
`data/raw/ham10000/checksums.json`. Dataverse's published MD5 values are
available from its API. Verify before training:

```bash
sha256sum data/raw/ham10000/HAM10000_metadata.tab
```

Metadata SHA-256 recorded after download:
`a430c61b1f42eb6b080ded6f7a9dbd2dd707cfe64db318e1ea62d43ab97a6505`
(10,016 lines including the header). Image archive checksums are written to
`checksums.json` once each download completes. The training pipeline does not
trust a checksum file that is absent; it fails loudly if the metadata columns
are missing.

## Metadata fields

`lesion_id, image_id, dx, dx_type, age, sex, localization, dataset`

- 10,015 images, 7,470 unique lesions, 7 diagnostic categories.
- Multiple images may belong to one lesion, which is why splitting is grouped
  by `lesion_id`.
- `age` is missing for 57 images. It is used only for description, never as a
  model input.

## Privacy

HAM10000 is a public research dataset; no participant-uploaded images are
written to this directory by the app. The Streamlit application keeps uploads
in memory only.

### Automatic download record

- Downloaded at (UTC): 2026-12-12T18:37:51+00:00
- Licence: CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 International)
- DOI: doi:10.7910/DVN/DBW86T
- SHA-256: `{"HAM10000_images_part_1.zip": "6202a599129c2efe81c25aea8586d422eeda8a4fae5df49dd7b7bbf956d419db", "HAM10000_images_part_2.zip": "9677f30118c21ecc667a147de369d89acb25efab046fd32f6b13ad677ce2d6d0", "HAM10000_metadata.tab": "a430c61b1f42eb6b080ded6f7a9dbd2dd707cfe64db318e1ea62d43ab97a6505"}`
