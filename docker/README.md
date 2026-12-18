# Kuration in Docker

Try Kuration in a browser, with nothing else to install. From the repository root:

```bash
mkdir -p data
docker compose up -d --build
```

Open <http://localhost:7333>. Video frames and Time series both start with built-in demo data.
Saved results lists everything you have saved, to download again.

| To | Run |
|---|---|
| See the log | `docker compose logs -f` |
| Stop it | `docker compose down` |
| Update it after changing the code | `docker compose up -d --build` |

It starts again when Docker does, until you stop it. Your files stay in `data/` either way.

Without Compose:

```bash
docker build -t kuration -f docker/Dockerfile .
docker run --rm -p 127.0.0.1:7333:7333 -v "$(pwd)/data:/data" kuration
```

## Video to frames

Upload an MP4, M4V or MOV, or put it in `data/`. Draw a region if you need one, set the rules,
then click **Process video**. Nothing is analysed until you do. By default the sharpest frame of
each motion event is kept: one image per vehicle passing a camera, for example.

**Draw a region** to count movement only where it matters. Choose Rectangle and drag, or choose
Polygon and click each corner, then the first one again. You can draw several. Drag a region or
its corners to adjust it, and press Delete to remove it. The browser remembers the regions for
each video.

| Rule | Default | What it means |
|---|---|---|
| Pixel change | 10 | How much a spot must brighten or darken between frames, out of 255 |
| Minimum area | 1% | How much of the region must be changing at once |
| Minimum duration | 0.2 s | Shorter movement is ignored |
| Minimum brightness | 10 | Average brightness of the whole picture, 0 to 255 |
| Minimum sharpness | 30 | Edge detail of the whole picture; blurry frames score low |
| One per event | on | Keep one frame each time something moves. An event ends after 1 s of stillness |
| One per interval | off | Keep one frame from each stretch of time instead, such as every second |
| Limit | 200 | The most frames to keep, and which to prefer when more pass |

**Show movement** highlights the parts of the current frame that count as moving, which helps
when choosing pixel change and area. The video is read once, so processing it again with
different rules or regions is quick.

**List or Grid**, above the extracted frames, shows them beside the video or as a grid in its place.
Click a frame in the grid to open it on the video.

Saved frames are downloaded as a ZIP and kept in `data/out/`:

```
frames/f000367_12.23s.jpg    full-resolution images: frame number and time
frames.csv                   each frame's brightness, sharpness and motion, and when its event began and ended
settings.json                the rules and regions used
```

The motion rule suits a fixed camera. If the camera itself moves, the whole picture changes, so
keep one frame per interval instead. The rules measure movement and picture quality, not content:
they cannot tell a person from a vehicle, and headlights sweeping the road count as movement.

## Time series

Upload a CSV or Parquet file, or pick a folder of them to treat each file as a session, then click
**Process data**. Kuration scores overlapping windows of rows, keeps the number you ask for, and saves them as NumPy shards
that `kuration.iter_shards(folder)` reads. Numeric columns must not have blank cells.

## Settings

Change these in `compose.yaml`, then run `docker compose up -d` again.

| Variable | Default | Meaning |
|---|---|---|
| `KURATION_MAX_UPLOAD_MB` | `4096` | Largest upload. Files placed in `data/` have no limit. |
| `KURATION_ALLOWED_HOSTS` | none | Names the page may be opened under, separated by commas, such as `workstation.lan`. `localhost` and IP addresses always work. |

There is no login. As set up here, it only accepts connections from your own computer. Change
`127.0.0.1:7333:7333` to `7333:7333` only on a network you trust: anyone who can reach it can
see, download and upload files. Requests that other websites make through your browser are refused.
