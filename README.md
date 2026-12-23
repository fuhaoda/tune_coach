# Tune Coach

[Open Tune Coach in your browser](https://fuhaoda.github.io/tune_coach/)

Press **Start** and allow microphone access. The GitHub Pages version runs
pitch detection, calibration, recording and playback on your device. Audio
stays in browser memory and is cleared when you close or reload the page.
Use **Hold to record** to capture up to ten seconds. Try headphones to keep
the metronome and playback from feeding back into the microphone.

This repo also supports a PySide6 desktop app and a self-hosted web app
with a FastAPI audio backend.

## Quick start on Mac

Double-click **Start-Tune-Coach.command** in Finder for the desktop app.
Double-click **Start-Tune-Coach-Web.command** for the browser version. It opens
[the local site](http://127.0.0.1:8000) and leaves its server in Terminal.
Press Control-C in that Terminal window to stop the web server.

From a terminal in this folder, use either command.

```bash
./start_local.sh
./start_web.sh --open
```

The launchers use the project's `.venv` and install missing components on
first use. Install Python 3.10+ first. The web build also needs Node.js 20+
and npm. The first launch needs an internet connection to install packages.
To choose another local port, run `./start_web.sh --open --port 8001`.

## Practice

- Start with **Base C = 130.8 Hz** and **Just Intonation**. The higher preset
  uses 261.6 Hz. Choose the song's **Key** without changing Base C. For example,
  1=D puts the tonic at 146.8 Hz and 1=G puts it at 196.0 Hz.
- **Calibrate (4s)** listens for the **1 of the selected key**. It calculates
  the corresponding C reference and keeps the key. A failed calibration keeps
  the previous reference. Skip this step when using a fixed reference.
- Press **Start** and allow microphone access. Use keys 1–7 for reference notes,
  Shift for the higher octave, and Control for the lower octave. The desktop
  app watches for stalled microphone callbacks and retries the current input.
- Hold **Recording** for up to ten seconds. **Shift** uses scale degrees.
  **Play** transposes the phrase by one fixed ratio based on its measured
  pitch. Zero plays the original. The last few shifted results are cached
  in memory. **Stop** discards an unfinished playback request.
- The self-hosted web client sends live audio to the connected Tune Coach server while
  listening. Nonzero shifts also send the recorded take to that server.
  Use a server you trust. An idle web session pauses after one minute.

## Recording Comparison Workflow

Tune Coach keeps practice recordings in memory only. After recording a phrase:

- Use `Save to Current` to copy the latest recorded audio and pitch/cent curve into the Current panel.
- The first saved Current recording also fills the Best panel automatically.
- Current and Best can be replayed and paused independently for comparison.
- Use `Promote to Best` when the Current take should replace the Best take.
- Saving a new Current or promoting to Best replaces the previous clip in that slot.

## Manual installation and development

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[desktop,web,dev]'
python -m pytest -q
(cd webapp && npm ci && npm run build && npm test)
```

Install just `.[desktop]` or `.[web]` for a single product. On Linux the
desktop version requires the system PortAudio library. The web version runs
without PortAudio or Qt. The desktop entry point is `python -m tune_coach`
and the backend is `python -m tune_coach.web.server`. For frontend development,
start the backend on port 8000 and run `npm run dev` in `webapp/`. The dev
server proxies API and WebSocket traffic to the backend. Production builds
include TypeScript checking.

The default shift backend is librosa. For the optional WORLD vocoder, install
`python -m pip install -e '.[world]'` in the same environment. A C++ toolchain
may be needed. Set `TUNE_COACH_SHIFT_BACKEND=world` before launching either app.
The optional dependencies include a setuptools version compatible with
pyworld 0.3.5. If WORLD cannot load, the application logs the fallback.

## GitHub Pages build

In `webapp/`, run `npm ci`, `npm test` and `npm run build:pages`.
Preview locally with `npm run preview -- --outDir dist-pages --base /tune_coach/`.
Publish the contents of `webapp/dist-pages/` and an empty `.nojekyll` file at
the root of the `gh-pages` branch. The site is served from that branch.
The source branch is `webapp-docker`. Its checks build both web variants.

The Pages build uses Web Audio and a local pitch detector with a 48 ms
analysis window. It shifts recordings in a worker using resampling and
waveform-similarity overlap-add (WSOLA), so vocal timbre can differ from
the Python version. Both versions shift the whole take by one ratio.

## Local web access

The local backend listens on 127.0.0.1 by default. To allow LAN connections,
use the HTTPS deployment below or explicitly set `--host 0.0.0.0` behind
a trusted proxy. The service has no login. Restrict access at the network
boundary. Uploads are limited to 5 MiB and 10 seconds, with up to two
concurrent shift requests per server process.

## Web App Docker Deploy (LAN + HTTPS)

Docker deploy exposes the app at:

- `https://<server-ip>:18863`

Start or rebuild:

```bash
docker compose up -d --build
```

Stop:

```bash
docker compose down
```

Check running status:

```bash
docker compose ps
curl -k https://<server-ip>:18863/api/health
```

## Update Procedure

Use this when code changed and you want to refresh deployment.

```bash
git pull
docker compose up -d --build --remove-orphans
```

If only Python/frontend code changed, this is enough. No manual container cleanup is needed.

## iPhone/iPad HTTPS Certificate Trust

`deploy/Caddyfile` uses `tls internal`. Mobile browsers require trusted HTTPS for microphone APIs.

Export local CA certificate:

```bash
docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt ./deploy/caddy-local-root.crt
```

Install and trust `deploy/caddy-local-root.crt` on iOS/iPadOS, then reopen Safari/Chrome and grant mic permission.

## Auto Start After Linux Reboot

Copy the committed snapshot from a checkout to a dedicated service directory. Local environments, git metadata and untracked files stay out of the copy.

```bash
sudo mkdir -p /opt/tune_coach
git archive HEAD | sudo tar -x -C /opt/tune_coach
sudo cp deploy/tune-coach.service /etc/systemd/system/tune-coach.service
sudo systemctl daemon-reload
sudo systemctl enable --now docker
sudo systemctl enable --now tune-coach
```

Check:

```bash
systemctl status tune-coach
docker compose -f /opt/tune_coach/docker-compose.yml ps
```

## Quick Troubleshooting

- White page on `:8000`: run `npm run build` in `webapp/` first.
- Web keyboard no sound in Safari: click any control once to unlock audio context, then press keys again.
- Mobile mic unavailable: HTTPS or certificate trust is not ready.
