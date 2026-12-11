# Local copies of D20's licence evidence

The sealed gate accepts only evidence files in the repository, so these copies stand in for the web
links that decision D20 (`decisions/p3_licences.json`) used to cite. Each LICENSE file was downloaded
from the commit D20 pins, and its SHA-256 is shown below (LF line endings, as stored in Git).

| File | Source | SHA-256 |
|---|---|---|
| `dfine_LICENSE_956d170.txt` | Peterande/D-FINE @ 956d1709314c2c6a4df6f34de232054578a7449f, `LICENSE` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` (matches D20 `dfine.licence_sha256`) |
| `pytorch_grad_cam_LICENSE_7043934.txt` | jacobgil/pytorch-grad-cam @ 704393448a7b0c620ee2c2b9597723f1d7f17b3d, `LICENSE` | `daaa1016faf5179309e91ba6b7656e0c3c36cdd1695ca1c91f215e668abc7403` (matches D20 `pytorch_grad_cam.licence_sha256`) |
| `rt_detr_LICENSE_29320b6.txt` | lyuwenyu/RT-DETR @ 29320b6fd828f8e0987a71426cf2d961b09dfed7, `LICENSE` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` (**does not match** D20 `rtdetrv2.licence_sha256` `1eb85fc9…`; the text is the standard Apache-2.0 licence, identical to D-FINE's. P3 should re-check which file that hash was taken from) |
| `dfine_issue_357.md` | https://github.com/Peterande/D-FINE/issues/357 | question and the repository collaborator's reply: COCO-only checkpoints are Apache-2.0; Objects365-derived ones are not commercially cleared |
| `tbx11k_terms_of_use.md` | https://mmcheng.net/tb/#terms-of-use | the page states CC BY 4.0; P1 records CC BY-NC-SA 2.0 in the annotation files (conflict, see D05) |
