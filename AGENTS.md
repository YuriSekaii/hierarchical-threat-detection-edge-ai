# Project rules

## Reports

- When you test a new approach or run a benchmark, write the result back as a report in `reports/` before you finish, even when the result is negative.
- One report file covers one finding, approach or method. A completely new idea or a new kind of work gets a new file named `MODIFICATION_REPORT_<TOPIC>.md`; more results on the same approach go into its existing file.
- Do not split a finding out of a report it is already written in. Fewer files is better; a new file is only for a topic no existing report covers.
- Small things need no report: typos, small bug fixes, renames, formatting.
- A report states the question, what was run (script and command), the numbers in a table, what was not checked, and where the files are.

## Commits

- Commit and push every change, without asking. Leave out weights, datasets and other large generated files.

## Standing constraints

- Never overwrite or rename the lab recordings in `data/lab_recordings/` or the shipped weights in `weights/`. New weights get a new file name.
- Take 002 (Oct 31) is a test recording: do not train on it and call the result a clean test. `data/Ground_Truth_Dataset` is the Stage 1 test set: never train on it.
- TensorRT engines run at 384x640 on both PCs.
- Stage 2 tests use the three-model recipe (ST-GCN, PoseConv3D, distilled PoseConv3D), not a substitute model.
- `ultralytics` is only in `.venv`; on Windows train with `workers=0` unless the script has a `__main__` guard.
- Current baselines: Stage 1 FP16 YOLO26x-distilled YOLO26n (`weights/stage1_yolo26n_kd26x_fp16.engine`, blueprint `weights/stage1_yolo26n_kd26x_fp16_fp16.onnx`, `conf=0.22`, `nms_iou=0.50`, `384x640`; PyTorch fallback `weights/stage1_yolo26n_kd26x_fp16_best.pt`), weapon gates (per-track `WeaponMotionGate` `min_move=0.15`, `max_move=6.0`, `arm_hits=3`, `static_hits=3` + `weapon_in_hand` `max_dist=0.5`), Stage 2a FP16 YOLO26x-distilled YOLO26n-pose (`weights/yolo26n-pose_kd26x_fp16.engine`, blueprint `weights/yolo26n-pose_kd26x_fp16_fp16.onnx`; PyTorch fallback `weights/yolo26n-pose_kd26x_fp16_best.pt`), and Stage 2b FP16 `relabel_v1` 3-model output blend (`weights/poseconv3d_tier3_relabel_v1.engine`, `weights/poseconv3d_dt3_relabel_v1.engine`, `weights/stgcn_relabel_v1.engine`; blueprints `weights/{poseconv3d_tier3_relabel_v1,poseconv3d_dt3_relabel_v1,stgcn_relabel_v1}.onnx`; PyTorch fallbacks `.pth` + `weights/reference_data_*_relabel_v1.pt` calibrated at `normal_q99`).
