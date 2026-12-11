# D-FINE issue #357: licence of the published pretrained weights

Source: https://github.com/Peterande/D-FINE/issues/357 (state: closed). Copied verbatim from the GitHub API.

## Question (2026-08-19T13:36:35Z)

**License status of the published D-FINE pretrained weights (follow-up to #162)**

Thank you for D-FINE. The repository code is Apache-2.0, but #162 (about commercial use of the Objects365-derived checkpoints) closed without a maintainer reply, so the status of the published weights remains unclear.

Could you confirm, separately for the `_coco` checkpoints and the `_obj365`/`_obj2coco` checkpoints (hosted under `Peterande/storage`, release `dfinev1.0`), whether they may be:

1. downloaded and used commercially,
2. redistributed (e.g., shipped inside a commercial product),
3. converted/exported to ONNX and deployed in that form,
4. used as the basis of benchmark/evaluation artifacts (metrics, reports)?

We understand the Objects365-derived weights may be constrained by the Objects365 terms regardless of your own intent — if that is your reading too, a statement that only the `_coco` weights are offered under Apache-2.0 would already be very helpful. Thank you!

## Reply by a repository collaborator (2026-08-19T15:06:43Z)

Thanks for following up on #162 , and sorry that the licensing status of the pretrained checkpoints was not made sufficiently clear.

To clarify our position: 
- D-FINE source code is released under the Apache-2.0 License. COCO-only checkpoints (\*_coco.pth) are also released by us under Apache-2.0.
- Objects365-derived checkpoints (*_obj365.pth and *_obj2coco.pth, including the “Objects365+COCO” models) should not be considered commercially cleared by the D-FINE Apache-2.0 license. These checkpoints have Objects365 in their training lineage, and the official Objects365 website states that the dataset is available for academic purposes only. We cannot grant rights that override the terms or rights of the Objects365 dataset/rightsholders.

For commercial use of the Objects365-derived checkpoints, you may obtain necessary permission from the relevant Objects365 rightsholders.
