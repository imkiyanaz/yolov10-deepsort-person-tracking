# Person Tracking & Motion Analytics with YOLO26 and DeepSORT

A computer vision project for **person detection, multi-object tracking, and video-based motion analytics**. This repository preserves the original YOLOv10 + DeepSORT implementation and includes a Kaggle notebook extending the pipeline with YOLO26, OpenCV visualization, and a controlled runtime comparison.

## Project versions

| Version | Environment | Main features |
| --- | --- | --- |
| Original | Local Python CLI (`src/`) | YOLOv10m, DeepSORT, bounding boxes, tracking IDs, FPS, optional annotated MP4 |
| Extended | [Kaggle notebook](https://www.kaggle.com/code/kianazesmaeili/real-time-person-tracking-with-yolo26-deepsort) | YOLO26m, DeepSORT, color-coded tracks, trajectories, image-plane heatmap, counts, CSV metrics, YOLOv10m comparison |

**Explore the full executed project:** [Real-Time Person Tracking with YOLO26 & DeepSORT on Kaggle](https://www.kaggle.com/code/kianazesmaeili/real-time-person-tracking-with-yolo26-deepsort). The notebook in this repository is an output-cleared version of the completed notebook, provided for source review and reuse.

## Project overview

The extended pipeline processes each readable video frame to:

1. Detect people with a pretrained YOLO model.
2. Convert the person detections into the bounding-box format expected by DeepSORT.
3. Associate detections using motion predictions and MobileNet appearance features.
4. Display confirmed, currently matched tracking IDs and color-coded bounding boxes.
5. Visualize recent trajectories and accumulate an image-plane activity heatmap.
6. Record processing speed and track counts, and save an annotated MP4 and CSV metrics.

```mermaid
flowchart LR
    A[Video frames] --> B[YOLO person detector]
    B --> C[DeepSORT]
    C --> D[OpenCV motion analytics]
    D --> E[Annotated video]
    D --> F[Heatmap and CSV metrics]
```

This is a **pretrained inference** pipeline, not a model-training project. Track IDs are temporary associations, not verified identities or a reliable count of distinct people.

## Runtime benchmark

Both medium-sized models were evaluated on the same football clip and NVIDIA Tesla T4 GPU with the same confidence threshold (0.20), input size (640), DeepSORT configuration, and visualization pipeline. The video metadata reported 284 frames at 1280 × 720 and 25 FPS; 268 frames were successfully decoded and processed by each model. The first 10 frames were excluded from steady-state timing.

| Metric | YOLOv10m | YOLO26m |
| --- | ---: | ---: |
| Processed frames | 268 | 268 |
| Timed frames | 258 | 258 |
| Pipeline FPS (higher is better) | 11.23 | 10.69 |
| Median pipeline latency (ms; lower is better) | 89.03 | 90.95 |
| Mean visible confirmed tracks | 11.72 | 11.65 |
| Total assigned track IDs observed | 31 | 32 |

The YOLOv10m pipeline was approximately 5% faster in this single run. Neither pipeline sustained the 25 FPS source-video rate. Timing includes detection, tracking and analytic drawing, but excludes video decoding, encoding and the timing overlay. The track counts are system outputs, not ground-truth accuracy measurements; the benchmark does not establish a general speed or accuracy advantage.

## Tech stack

- Python, PyTorch and Torchvision
- Ultralytics YOLO (YOLOv10m and YOLO26m)
- DeepSORT (`deep-sort-realtime`, MobileNet appearance embedder)
- OpenCV, NumPy, pandas and Matplotlib
- Kaggle Notebooks (extended experiment)

The recorded Kaggle session used Ultralytics `8.4.269`, `deep-sort-realtime` `1.3.2`, PyTorch `2.11.0+cu130`, Torchvision `0.26.0+cu130`, and OpenCV `4.14.0`. Versions are recorded by the notebook at runtime; `requirements.txt` remains the original local CLI dependency list.

## Repository structure

```text
.
├── src/
│   ├── main.py
│   ├── yolo_detector.py
│   └── yolo_tracker.py
├── notebooks/
│   └── person-tracking-yolo26-deepsort.ipynb
├── video/
│   └── README.md
├── docs/
│   └── project_documentation.pdf
├── requirements.txt
├── .gitignore
└── README.md
```

## Run the extended Kaggle notebook

1. Open the [published notebook](https://www.kaggle.com/code/kianazesmaeili/real-time-person-tracking-with-yolo26-deepsort), or import [`notebooks/person-tracking-yolo26-deepsort.ipynb`](notebooks/person-tracking-yolo26-deepsort.ipynb) into a Kaggle notebook.
2. Enable a GPU if available and Internet for the dependency and pretrained-weight downloads.
3. Attach an authorized input video. The notebook currently searches `/kaggle/input` for `football.mp4`; change the filename in the input cell if you supply a different video.
4. Run all cells in order. The configuration defaults to running both models with a 300-frame limit.
5. Inspect the visual results and saved files under `/kaggle/working/person_tracking/`.

The experiment generates per-model `tracked.mp4`, `preview.png`, `heatmap.png`, and `frame_metrics.csv` files, as well as `model_comparison.csv`, `environment_versions.csv`, and `experiment_config.json`.

The repository intentionally does not distribute the original football broadcast clip, embedded video outputs or pretrained weights. Use footage that you are authorized to process and share.

## Run the original local CLI

The original YOLOv10 source files are preserved as a reusable command-line implementation.

```bash
git clone https://github.com/imkiyanaz/yolov10-deepsort-person-tracking.git
cd yolov10-deepsort-person-tracking
pip install -r requirements.txt
```

Provide a local input video (for example `video/football.mp4`):

```bash
python src/main.py --source video/football.mp4
```

To set the confidence threshold and save an annotated result:

```bash
mkdir -p outputs
python src/main.py \
  --source video/football.mp4 \
  --model yolov10m.pt \
  --confidence 0.2 \
  --output outputs/tracked.mp4
```

For headless environments:

```bash
python src/main.py --source video/football.mp4 --no-display
```

### Detector–tracker interface

The local detector retains only the **person** class and sends the following detection tuple to DeepSORT:

```text
([left, top, width, height], confidence, class_name)
```

The tracker combines motion and appearance information. The extended notebook only draws confirmed tracks matched in the current frame; internal tracks may persist temporarily through detection gaps.

## Limitations and future work

- The benchmark uses a single short clip and a single run per model. Quantitative detection or tracking accuracy requires annotated ground-truth data, additional clips, and evaluation metrics such as mAP, IDF1, HOTA and MOTA.
- Pipeline throughput depends on hardware, input resolution, detection count, tracker implementation, and visualization. Both tested models ran below the source video rate; lighter models and runtime optimization are possible future work.
- Track IDs may switch. The image-plane heatmap and trajectories are affected by camera motion and are not calibrated field coordinates. Camera-motion compensation and pitch mapping could improve sports analytics.
- The annotated output video contains processed frames without the original audio track.

## Documentation and references

- [Original coursework documentation (YOLOv10 version)](docs/project_documentation.pdf)
- [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/)
- [DeepSORT paper](https://arxiv.org/abs/1703.07402)
- [DeepSORT Realtime implementation](https://github.com/levan92/deep_sort_realtime)
- [OpenCV documentation](https://docs.opencv.org/)
