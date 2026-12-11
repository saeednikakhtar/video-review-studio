# Credits

The tracking worker uses [jsfeat](https://github.com/inspirit/jsfeat). Its license is in `web/vendor/jsfeat-LICENSE.txt`. The point check follows the [OpenCV optical-flow example](https://github.com/opencv/opencv/blob/4.x/samples/python/lk_track.py).

## Models

The weights and prompt arrays are local data. The `models/` directory in this checkout contains the model manifest and license notices.

| File | Upstream material | Terms |
| --- | --- | --- |
| `drone-field.onnx`, `drone-field-wide.onnx` | [sapoepsilon YOLO11s drone detector](https://huggingface.co/sapoepsilon/yolov11s-drone-detector/tree/58897d6d6fadda9dfec979fd5dd7ad9040e73365), converted locally from the same `best.pt` at two input sizes | Upstream checkpoint lists Apache 2.0. YOLO11 architecture and export adaptations use the Ultralytics AGPL terms. |
| `drone-yolo26s-1280.onnx` | [illimax YOLO26s drone detector](https://huggingface.co/illimax/yolo26s-drone/tree/f5309759bd1248b5889013aa0509390ecf17a8db) | AGPL 3.0 |
| `car-yolov8n-coco.onnx` | [Unileon Robotics ONNX export](https://huggingface.co/unileon-robotics/YOLO8-ONNX/tree/66e5888954d3454da709847e77b36df31f756aa9) of [Ultralytics YOLOv8n](https://huggingface.co/Ultralytics/YOLOv8) | AGPL 3.0 |
| `car-yolo11s-visdrone.onnx` | [RISEF YOLO11s VisDrone](https://huggingface.co/RISEF/yolov11s-visdrone/tree/16d8d1709ae6fd7a9920398fbed5612e6208e0f0) | AGPL 3.0 model card. See the [VisDrone project](https://github.com/VisDrone/VisDrone-Dataset) for dataset terms. |
| `clip-b32-vision-q8.onnx`, `clip-b32-prompts.npy` and `clip-b32-drone-parts.npy` | [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), [Xenova quantized ONNX export](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523/onnx). The prompt vectors are precomputed from the corresponding text model. | MIT. See `models/COPYING-CLIP.txt`. |
| `car-yolox-coco.onnx` | [OpenCV Zoo YOLOX-S](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox) | Apache 2.0 |

## Recordings

The two assignment recordings were provided with the assignment. Keep any terms and credits for additional library clips with the local media.

`examples/mini-orbit.mp4` is a silent MP4 conversion of Wikideas1's DJI Mini 2 360 view video, dedicated to the public domain under CC0 1.0. [Source](https://commons.wikimedia.org/wiki/File:DJI_Mini_2_360_view_video.webm)
