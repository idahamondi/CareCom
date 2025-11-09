# CareCom Glove

A smart glove system for healthcare communication, featuring gesture recognition using machine learning and TinyML for embedded deployment.

## Project Structure

```
CareCom_Glove/
├── AI_Model/          # Initial model development and data processing
├── ml/                # Production ML pipeline (TinyML-ready)
├── Firmware/          # ESP32 firmware and embedded code
├── Mobile_App/        # Mobile application (in development)
└── Docs/              # Documentation and design reports
```

## Features

- **Gesture Recognition**: Machine learning model for recognizing healthcare-related gestures
- **TinyML Integration**: Optimized TensorFlow Lite Micro models for ESP32
- **Real-time Inference**: Embedded inference on microcontroller
- **Data Processing**: Preprocessing and normalization pipelines

## Getting Started

### ML Pipeline

See [ml/README.md](ml/README.md) for detailed instructions on training and deploying the gesture recognition model.

### Firmware

The firmware directory contains Arduino/ESP32 code for gesture recognition and communication.

### Requirements

- Python 3.8+
- TensorFlow 2.14+
- Arduino IDE / PlatformIO
- ESP32 development board

## License

[Add your license here]

## Contributors

[Add contributors here]

