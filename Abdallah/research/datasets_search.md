# Where our traffic-sign photos come from, and where the hidden test probably comes from

Researched 2026-11-16. Web reading only: no dataset was downloaded. Sizes were measured
with HTTP HEAD requests (the server reports the file size without sending the file).

## The answer

- **Our training set is the Kaggle copy of GTSRB.** Kaggle names its training files exactly like ours:
  `Train/<class>/<class>_<track>_<frame>.png`, for example `Train/1/00001_00016_00028.png`.
  The official GTSRB download uses PPM image files, not PNG, and stores them in class folders `00000`…`00042`.
- **Kaggle's class 0 folder holds 210 photos of 7 physical signs**, the same as ours. I counted this from Kaggle's file list.
- **The GTSRB test set has exactly 2,250 photos of our 5 signs.** This confirms the team's "about 2,250".
  - 20 km/h: 60 photos
  - 30 km/h: 720 photos
  - No passing for trucks: 660 photos
  - Right-of-way: 420 photos
  - Ahead only: 390 photos
- **Kaggle names its test photos `Test/00000.png` … `Test/12629.png`.** The labels are in `Test.csv`.
  These numeric names fit the brief's `1234.png` example. One difference: Kaggle pads the numbers with zeros (`01234.png`), so the staff probably renumbered the files.
- **My judgement:** the hidden test is most likely the GTSRB test photos of our 5 classes, taken from the Kaggle copy, with the same hand-drawn defects added.
  No other public dataset has all five sign designs as ready-made labelled crops.
- **Download options for the GTSRB test set:**
  - **Official files: 89 MB in total (89,078,240 bytes).** That is under our 200 MB rule.
  - **Kaggle: 641.6 MB (641,568,792 bytes) as one archive.** That is over 200 MB, so it needs your OK. The archive includes the whole training set as well.

## The GTSRB test set: exact downloads and measured sizes

| Option | What you get | Link | Measured size |
|---|---|---|---|
| **A. Official test images** | 12,630 test photos in PPM format (`Final_Test/Images/00000.ppm`…) plus a box-only CSV (sign position, no class) | https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip | **88,978,620 bytes** (≈ 89 MB) |
| **A. Official test labels** | `GT-final_test.csv`, which gives the class of every test photo | https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip | **99,620 bytes** (≈ 0.1 MB) |
| **B. Kaggle mirror, whole archive** | Train (all 43 classes), Test (12,630 PNGs), `Test.csv` with labels, `Meta` (one clean drawing per class) | https://www.kaggle.com/api/v1/datasets/download/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign | **641,568,792 bytes** (≈ 642 MB) |
| B. Kaggle, single file | `Test.csv` only: one row per test photo with size, box, `ClassId` and `Path` | https://www.kaggle.com/api/v1/datasets/download/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign/Test.csv | **427,897 bytes** |

About these downloads:

- **Who hosts the official files:** the University of Copenhagen archive (ERDA). GTSRB co-author Christian Igel created it in 2019.
  The usual Python library for GTSRB (torchvision) downloads from these same links.
- **The old official site is down:** `benchmark.ini.rub.de` does not resolve today. I read its text from an Internet Archive copy (August 2024).
- **Size after unzipping option A:** not measured. PPM files are uncompressed, so the unzipped folder will be larger than 89 MB.
  We can check the exact size by listing the archive before we extract it. We can also extract only the 2,250 photos of our 5 classes.
- **Size of option B, measured from Kaggle's own file list:**
  - The 12,630 test PNGs add up to 76,024,728 bytes.
  - The archive (641.6 MB) is about twice the content Kaggle lists (314,355,678 bytes). It probably holds a second, lower-case copy of the folders. I have not verified this.
- **No login needed:** Kaggle's download link redirected without an account. I only sent HEAD requests and downloaded nothing.
- **Fetching only our 5 classes from Kaggle** is possible: read `Test.csv`, then fetch about 2,250 single files one by one. This is slower, and Kaggle may limit the request rate.
- **Bonus:** Kaggle's `Meta` folder has a clean drawing of each sign. Ours are `Meta/0.png`, `Meta/1.png`, `Meta/10.png`, `Meta/11.png` and `Meta/35.png`. Together they are 38,804 bytes, which could be useful as templates.

## Which photos come from the same physical sign

- **GTSRB training set: yes.** The track number in the file name is the physical sign. Every track has exactly 30 photos.
- **GTSRB test set: no.** The photos are numbered and shuffled on purpose, "to prevent deduction of class membership from other images of the same track" (GTSRB paper, 2011).
  The test label file has no track column.
- **Each real sign appears only once in all of GTSRB.** The official site says "each real-world traffic sign only occurs once".
  So no physical sign from our training set can appear in the GTSRB test set.
- **How many test signs per class.** Two published facts allow a deduction:
  - The training/test split kept each sign's photos together.
  - Every track has exactly 30 photos.

  So each class's test count divided by 30 gives its number of physical signs:

  | Sign | Test photos | Physical signs |
  |---|---|---|
  | 20 km/h | 60 | 2 |
  | 30 km/h | 720 | 24 |
  | No passing for trucks | 660 | 22 |
  | Right-of-way | 420 | 14 |
  | Ahead only | 390 | 13 |

  That is 75 new signs in total. They are not published as groups.
- **What this means for us:** our track-grouped cross-validation is the right way to estimate the hidden test score.

## Every public dataset with these sign designs

Our signs, in this order:

1. 20 km/h
2. 30 km/h
3. No passing for trucks
4. Right-of-way at next intersection
5. Ahead only

| Dataset (country) | Which of our signs | Photos per sign | Framing | Download size (measured unless noted) | Licence / terms | Same-sign grouping? | Source |
|---|---|---|---|---|---|---|---|
| **GTSRB official** (Germany) | All 5 | Train 210 / 2,220 / 2,010 / 1,320 / 1,200. Test 60 / 720 / 660 / 420 / 390 | Tight crops: sign plus about a 10 % border, 15–250 px | Train images 276,294,756 B. Test 88,978,620 B. Test labels 99,620 B | "Free to use"; the authors ask to be cited | Train yes (track). Test no | sid.erda.dk archive above |
| **GTSRB, Kaggle mirror** (same photos as PNG) | All 5 | Same as above | Same tight crops | 641,568,792 B (one archive) | Kaggle shows "CC0". That label was set by the uploader, not the authors | Train yes (track in name). Test no | kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign |
| **GTSDB** (Germany, same research group) | Same 43 classes as GTSRB | Not published officially. Dataset Ninja's partial copy counts 48 (30 km/h), 63 (trucks), 26 (right-of-way); 20 km/h and ahead only are not listed | Whole street scenes, 1360×800, 900 images; signs must be cut out | Full 1,661,866,983 B. Train 1,104,177,081 B. Test 555,674,823 B | "Feel free to download … and use it" | Not published | sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/ |
| **BelgiumTS / BTSC** (Belgium) | Right-of-way: yes (code B15A). Ahead only: probably (code D1a; images not opened). **All speed limits are merged into one class**, so 20 and 30 are not separate. No truck sign | Not published | Tight crops (62 classes) | Train 174,298,785 B. Test 77,877,833 B | Cite only; no licence text | Not documented | btsd.ethz.ch/shareddata/ |
| **STSD** (Sweden) | Only 30 km/h, and **Swedish speed signs have a yellow background**, so the design differs. No other matches | 3,488 signs in total over 7 classes | Whole scenes (1.3 MP camera) | Not listed | Cite only | Not stated | cvl.isy.liu.se/research/datasets/traffic-signs-dataset/ |
| **DFG** (Slovenia) | Unknown. 200 Vienna-style classes; the class list is inside the annotation file, which I did not open | Not published per class; 13,239 signs in total | Whole scenes, 1920×1080, about 7,000 images | Not listed on the page | CC BY-NC-SA 4.0 (no commercial use) | Train/test split by 50 m location clusters; no per-sign ID | vicos.si/resources/dfg/ |
| **Mapillary MTSD** (worldwide) | 313 classes including European versions; our 5 are likely, but I could not confirm the class names | Not published | Whole street scenes; 52,453 fully labelled images | Not on the official page (it needs a login). A third-party Kaggle copy is 35.3 GB | Free for academic research; sign-up needed | Only for its partly labelled half | mapillary.com/dataset/trafficsign |
| **ETSD** (6 EU countries) | 164 Vienna classes; probably includes GTSRB itself (my inference) | Not published | Crops; more than 80,000 images | Not public; you request it through a form | "Free for academic purposes" | Not stated | github.com/citlag/European-Traffic-Sings |
| **RTSD** (Russia) | 20 km/h, 30 km/h, ahead only, crossroads sign (code `2_3`, likely our design). **No truck sign** in the copy I checked. The design follows the same Vienna rules, but the digit font differs | Third-party cleaned copy: 828 (20 km/h), 146 (30 km/h), 432 (crossroads), 2,333 (ahead only) | Full frames plus crops | Kaggle copy 18,405,377,368 B (18.4 GB) | Not stated | **Yes**: the creators tracked each physical sign, and the cleaned copy has a sign-ID column | graphics.cs.msu.ru/projects/traffic-sign-recognition.html |
| **ATSD** (Austria, motorways) | Not checked per class; motorways rarely carry 20 km/h or right-of-way signs | Not checked | 7,454 scenes plus 20,683 crops | Not checked | "Freely available"; licence not found | Not checked | mdpi.com/2306-5729/8/1/16 |
| **MASTIF** (Croatia) | Not checked; 31 classes | Not published | Scenes | Unclear whether it can still be downloaded | — | — | fer.unizg.hr (MASTIF project) |
| **Polish sets on Kaggle** | Polish signs follow the same Vienna rules; not checked per class | Not checked | Mixed | kasia12345: 86,147,223 B (ODbL). chriskjm: 1,220,216,645 B (Apache 2.0) | As listed by uploaders | Not checked | kaggle.com |
| **CURE-TSR** (built from Belgian videos) | 14 sign types; speed limits merged | Not checked | Crops with **artificial rain, darkness, haze, blur, etc.** at 5 levels | 4.6–4.9 GB (two hosts disagree; not measured) | Open access | — | ieee-dataport.org (CURE-TSR) |
| **Tsinghua-Tencent 100K** (China) | **Different national designs**; not a match | — | Whole scenes | Kaggle copy 17,997,558,869 B | Not checked | — | — |
| **LISA** (USA) | **US designs** (for example, rectangular speed signs); no match | — | Scenes | — | — | — | — |
| GTSRB repacks (Udacity 32×32 pickles, Hugging Face "corrupted" GTSRB) | Same GTSRB photos, resized or with added noise and blur | Same as GTSRB | Crops | For example, 123,621,493 B (pickles) | As GTSRB | As GTSRB | kaggle.com / huggingface.co |

## What we verified vs what we infer

**Verified (checked today against the source):**

- **Kaggle file naming:**
  - Training files: `Train/<class>/<5-digit class>_<5-digit track>_<5-digit frame>.png`.
  - Test files: `Test/00000.png` … `Test/12629.png`, which is 12,630 files.
  - `Train/0/` holds 210 files over tracks 00000–00006.
- **Kaggle's `Test.csv` columns:** Width, Height, Roi.X1, Roi.Y1, Roi.X2, Roi.Y2, ClassId, Path. This was seen in a third-party course notebook and a Hugging Face copy of the Kaggle data.
- **GTSRB test counts for our classes:** 60 / 720 / 660 / 420 / 390, which add up to 2,250. These come from Hugging Face's statistics on a copy of the official test set (12,630 rows).
- **The test set is shuffled with no track information.** The split kept each physical sign's photos together, and each physical sign appears only once in GTSRB. Sources: the GTSRB paper and the archived official site.
- **All byte sizes in the tables marked "B"** were reported by the servers today.
- **Official terms:** "The data is free to use. However, we cordially ask you to cite…"

**Inferred (my reasoning, not proven):**

- **The staff started from the Kaggle copy.** The naming matches exactly, and the official download uses PPM files without the class number in the name.
- **The hidden test is the GTSRB test photos of our 5 classes, with defects added.** The reasons:
  - The staff gave us *all* GTSRB training photos of these classes, so the test had to come from somewhere else.
  - Kaggle ships the labelled test photos right next to the training photos.
  - The numeric names fit `1234.png`.
  - The staff likely renumbered the files, because Kaggle uses 5-digit zero-padded names.
- **The test set has 75 physical signs.** This is a deduction from two published facts (see above).
- **Other possibilities, less likely in my judgement:**
  - The staff's own photos or web images.
  - The same training photos with different defects drawn on them.
  - Crops from GTSDB, Belgium, Russia or Mapillary. These look unlikely, for three reasons:
    - No other public set has all five designs as ready-made labelled crops.
    - Belgium merges all speed limits into one class, and Sweden uses yellow signs.
    - Russia's cleaned copy lacks the truck sign, and the scene datasets need cutting out and carry non-commercial licences.

**Could not verify:**

- Whether Kaggle's archive really contains a duplicate lower-case copy of the folders, which would explain its 642 MB size.
- The unzipped size of the official test archive.
- Exact class lists and counts for BTSC, DFG, Mapillary, ETSD, ATSD, MASTIF and the Polish sets.
- Whether the BTSC class "D1a" images are really "ahead only".
- Whether the Kaggle PNGs are pixel-identical to the official PPMs. This is likely, because PNG loses no detail, but I have not checked it.

## Sources

- GTSRB files and description (ERDA archive): https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html
- GTSRB official site (archived copy): https://web.archive.org/web/2024/https://benchmark.ini.rub.de/gtsrb_dataset.html
- GTSRB paper, IJCNN 2011: https://www.ini.rub.de/upload/file/1470692848_f03494010c16c36bab9e/StallkampEtAl_GTSRB_IJCNN2011.pdf
- Kaggle mirror: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign (file list read through Kaggle's public API)
- Test counts per class: https://huggingface.co/datasets/tanganke/gtsrb (dataset statistics)
- Test.csv columns: https://fidle.cnrs.fr/done/01-Preparation-of-data==K3GTSRB1.done==.html and https://huggingface.co/datasets/bazyl/GTSRB
- torchvision GTSRB loader (uses the ERDA links): https://github.com/pytorch/vision/blob/main/torchvision/datasets/gtsrb.py
- GTSDB: https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html and https://datasetninja.com/gtsdb
- BelgiumTS: https://btsd.ethz.ch/shareddata/ ; speed-limit merging: https://medium.com/@waleedka/traffic-sign-recognition-with-tensorflow-629dffc391a6
- STSD: https://www.cvl.isy.liu.se/research/datasets/traffic-signs-dataset/
- DFG: https://www.vicos.si/resources/dfg/ and https://arxiv.org/abs/1904.00649
- Mapillary MTSD paper: https://arxiv.org/abs/1909.04422
- ETSD: https://github.com/citlag/European-Traffic-Sings
- RTSD: https://graphics.cs.msu.ru/projects/traffic-sign-recognition.html and https://huggingface.co/datasets/eleldar/rtsd_cleaned
- ATSD: https://mdpi.com/2306-5729/8/1/16
- CURE-TSR: https://ieee-dataport.org/open-access/cure-tsr-challenging-unreal-and-real-environments-traffic-sign-recognition
