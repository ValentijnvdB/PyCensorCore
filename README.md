# CensorCore
CensorCore is a python module to censor images and videos in real-time. 

## Building from source

### Prerequisites
- CUDA Toolkit 11.8+
- CMake 
- Python 3.9+

### Dependencies

**C++ Dependencies**
- [OpenCV4](https://github.com/opencv/opencv)
- [Clipper2](https://github.com/AngusJohnson/Clipper2)
- [yaml-cpp](https://github.com/jbeder/yaml-cpp)

**Python Dependencies**
- ```scikit-build-core```
- ```pybind11```
- ```onnxruntime``` or ```onnxruntime-gpu```

Install into your environment with:
```bash
pip install scikit-build-core pybind11 onnxruntime
```
or for the gpu variant:
```bash
pip install scikit-build-core pybind11 onnxruntime-gpu
```

### Installation
If you've successfully installed all dependencies, installing the CensorCore module is as easy as cloning and installing using pip.
```bash
git clone https://github.com/ValentijnvdB/PyCensorCore.git
cd CensorCore
pip install .
```

### Verify
```bash
python -c "import censor_core; print('OK')"
```
This should print ```OK``` and nothing else. 