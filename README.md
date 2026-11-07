# CensorCore
CensorCore is a Python module (C++ with pybind11) to censor images and videos in real-time.

> **Note:** the `v2` branch is a work in progress towards a model-agnostic 2.0 release.
> The Python API on this branch is not stable yet.
> Coming from 1.x? See [MIGRATION.md](MIGRATION.md).

## Building from source

### Prerequisites
- CMake 3.21+
- A C++20 compiler (GCC 11+, Clang 14+, MSVC 19.30+)
- Python 3.10+
- CUDA Toolkit 11.8+ (only for the GPU build)
- `ffmpeg` and `ffprobe` on `PATH` (runtime, for video)

### Dependencies

**C++ Dependencies**
- [OpenCV4](https://github.com/opencv/opencv)
- [Clipper2](https://github.com/AngusJohnson/Clipper2)
- [yaml-cpp](https://github.com/jbeder/yaml-cpp)
- [nlohmann/json](https://github.com/nlohmann/json) 3.x

**Python Dependencies**
- `scikit-build-core`
- `pybind11`
- `onnxruntime` or `onnxruntime-gpu`
- `numpy`

Install into your environment with:
```bash
pip install scikit-build-core pybind11 onnxruntime numpy
```
or for the GPU variant:
```bash
pip install scikit-build-core pybind11 onnxruntime-gpu numpy
```

### Installation
```bash
git clone https://github.com/ValentijnvdB/PyCensorCore.git
cd PyCensorCore
pip install .                       # GPU build
CENSOR_CORE_CUDA=0 pip install .    # CPU-only build
```

If CMake picks up the wrong copy of a dependency (for example a shared `yaml-cpp` from an
active conda environment that is not on the runtime library path), point it at the right one:
```bash
pip install . --config-settings=cmake.define.yaml-cpp_DIR=/usr/local/lib/cmake/yaml-cpp
```

### Verify
```bash
cd /tmp && python -c "import censor_core; print('OK')"
```
Run this outside the repository: inside it, the `censor_core/` source folder shadows the installed package.

## Tests
```bash
pip install pytest
pytest
```
The tests need the models in `./models` (or `$CENSOR_CORE_MODELS`): `640m.onnx`, `pfld.onnx` and
`yolo/yolo26n-seg.onnx`. Test images are taken from the `ultralytics` package
(or `$CENSOR_CORE_TEST_IMAGES`). Regenerate the golden files with `pytest --update-goldens`.
