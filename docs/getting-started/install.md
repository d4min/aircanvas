# Install

## Requirements

- Python 3.8+
- A webcam/camera

## Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
```

## Install dependencies

```bash
pip install -r requirements.txt
```

## `pyaudio` troubleshooting

### macOS

If `pip install pyaudio` fails, install PortAudio first:

```bash
brew install portaudio
pip install pyaudio
```

### Ubuntu / Debian

```bash
sudo apt-get update
sudo apt-get install -y portaudio19-dev python3-dev
pip install pyaudio
```

### Windows

On Windows, the easiest path is typically a prebuilt wheel for your Python version, then:

```bash
pip install pyaudio
```
