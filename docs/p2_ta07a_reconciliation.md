# TA-07a reconciliation: 2,800 vs 3,302 official test images

**Owner:** Atul (P2, C17 owner) · **Checker:** Kunal (P4, challenge evaluation) · **Status:** for P4 check

**Method: metadata only**, as allowed by TA-07a clause 1 (P1-07 rev 4). This means directory and file
listings, file names, file counts, the archive's index, the image lists and annotation-JSON entries. No
image was opened, decoded, viewed or hashed, and nothing was scored. Reproduce with:

    py -I scripts/p2_46_ta07a_inventory.py <TBX11K folder> <TBX11K.zip>

The output is `artifacts/p2/ta07a/inventory.json` (counts only, no image IDs).

## 1. Source inventory and release

| Item | Value |
|---|---|
| Archive | `TBX11K.zip`, 3,306,757,175 bytes |
| SHA-256 | `890d309b7ecaead989f527ff6eb756194cd89200cbe71c7287d1895ef0b2beab` |
| Release | No version number in the archive. The README describes the CVPR 2020 release (`TBX11K_CVPR2020.pdf` is included). |
| Files in the archive | 13,101 (12,278 images = 8,400 + 576 + 3,302; 823 other: annotations, lists, code, docs) |

## 2. Image-ID definition

An image ID is the file stem, for example `tb0003`. The train and val IDs are prefixed by source folder
(`h`, `s`, `tb`). The test files are named `unknown_*`. Test IDs therefore carry no source or label
information, and they cannot be linked to any source dataset by name.

## 3. Counts by official split

| Population | Files | Image list | Annotation JSON |
|---|---|---|---|
| TBX11K train | in `health`, `sick`, `tb` | `TBX11K_train.txt`: 6,600 | |
| TBX11K val | in `health`, `sick`, `tb` | `TBX11K_val.txt`: 1,800 | |
| TBX11K train + val | 8,400 (`health` 3,800 · `sick` 3,800 · `tb` 800) | `TBX11K_trainval.txt`: 8,400 | `TBX11K_trainval.json`: 8,400 images |
| Extra train + val (four small public sets) | 576 in `imgs/extra/` (DA+DB 176, Montgomery+Shenzhen 400) | `all_trainval.txt`: 8,976 = 8,400 + 576 | `all_trainval.json`: 8,976 images |
| Test (`imgs/test/`) | **3,302** | `all_test.txt`: 3,302 | `all_test.json`: 3,302 images, 0 annotations |

There is no `TBX11K_test.txt`. The only test list is the `all_` list, and it names every file in
`imgs/test/` (3,302 in the folder, the list and the JSON, with no mismatch). No test file name matches
a train, val or extra file name.

## 4. Why 3,302 and not 2,800

The README (line 8) gives the reason. The data from four small TB datasets, DA (156), DB (150),
Montgomery (138) and Shenzhen (662), is split as follows:

- part is used as train and val, in `imgs/extra/`;
- "the rest of the data in these four datasets **and our 2800 testing X-rays**" form the new test set,
  `all_test.txt`.

So 3,302 = 2,800 TBX11K test images + **502** images from DA, DB, Montgomery and Shenzhen.

**Open residual (28 images).** The four sets total 1,106 images. 576 of them are in `imgs/extra/`,
which leaves 530, but the test set holds 502. Metadata alone cannot explain the 28-image difference:
the test names are anonymised and the test JSON has no annotations. Possible causes are images the
authors dropped, or source counts in the README that differ from the files.

## 5. Overlap-check method

Section 3 compared **IDs only**, by file name. Because the test file names are anonymised, an ID
check cannot show whether a test image duplicates a train, val or extra image, or one of the
project's own external cohorts. A content check (embeddings or hashes of test images) is **not**
covered by this reconciliation. Under TA-07a clause 1 it needs separate written team approval before
P4-13.

## 6. The population C17 excluded

C17 v1 ran on exactly the **8,400 TBX11K train + val** images (`TBX11K_trainval.txt`, and C01 v0's
8,400 rows). It excluded:

- all 3,302 test images (no access);
- the 576 `imgs/extra/` images, which are not in C01.

## 7. Consequence for P4-13 (challenge evaluation)

The 502 extra test images come from DA, DB, Montgomery and Shenzhen. P2 has scored images from DA/DB
and from Montgomery and Shenzhen as external cohorts. Some of the 502 are therefore probably images
P2 has already seen, so a P2 result on `all_test` is not fully blind. Two options:

1. restrict the challenge result to the 2,800 TBX11K test images, if the evaluation server or the
   annotations allow it; or
2. run an approved content-level overlap check against P2's external cohorts before P4-13, and
   report the excluded count and final denominator.

This needs a P4 decision. Neither option is started here.
