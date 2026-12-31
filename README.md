# YT Notation Extract

Turn sheet music already visible in a local MP4 into a printable PDF. The tool combines frames to reduce moving highlights and stitches overlapping score views, so you can collect a score that appears a few systems at a time.

The video must be on disk. The PDF contains images of the score. Results are best when staff lines are clear, the notation stays in a fixed area, and each view holds long enough to capture.

## Quick start

Install Git and Python, then run these commands in a terminal. The examples were tested on Windows with Python 3.11. If your Windows setup uses the Python launcher, substitute `py` for `python`.

```sh
git clone https://github.com/CortexFire/YT-Notation-Extract.git
cd YT-Notation-Extract
python -m pip install -r requirements.txt
```

### Windows launcher

1. Double-click [Launch Sheet Video To PDF.bat](Launch%20Sheet%20Video%20To%20PDF.bat), which uses the `py` launcher. You can also run `python windows_app.py` from the repository folder.
2. Enter the MP4 path. Press Enter at the notation-area prompt to detect the score automatically.
3. Choose where to save the output, whether to keep review files, and the PDF orientation. If you save next to `video.mp4`, the PDF is named `video_sheet_music.pdf` and optional review files go in `video_sheet_music_assets/`.

### Command line

Replace `input/video.mp4` with your local MP4 path. Quote paths that contain spaces.

```sh
python main.py --input "input/video.mp4" --output "output/sheet_music.pdf"
```

The command writes `output/sheet_music.pdf` plus review files under `output/`. The default page size is US Letter in portrait orientation. Run `python main.py --help` for all options.

## Outputs and review

| File or folder in `output/` | What it contains |
| --- | --- |
| `sheet_music.pdf` | The printable score |
| `localization/roi_preview.jpg` | The detected or manually selected crop drawn on the first frame |
| `stable_views/` and `extracted_regions/` | JPEGs of the cleaned score views and extracted regions |
| `stitched_pages/` | JPEGs of the pages used to make the PDF |
| `manifest.json` | Crop coordinates, source timestamps, duplicate flags, and warnings |

Use `--no-debug-files` for PDF-only output. Use `--no-review-assets` to skip the crop preview and both sets of score-view images while keeping the stitched pages and manifest. Use `--output-dir` to move the review files independently of the PDF.

Use a dedicated review folder. By default, a run clears the generated asset folders and the previous manifest in that folder before processing. `--no-clean-output` skips this cleanup. An output PDF, manifest, or crop preview can still replace a file at the same path.

## When the score is hard to detect

Instructors, keyboards, and captions outside the crop are excluded from score comparison. Moving highlights over the notation can be reduced by combining frames of the same score view. The tool can stop with an error if it cannot find a reliable crop or remove an overlay cleanly.

If automatic detection fails or the crop preview cuts off notation, pass `--notation-roi x,y,width,height`. Use source-video pixels measured from the top-left corner. For example, on a 640 × 360 video where the score occupies the top strip, you could use this command. Adjust the rectangle to fit your video.

```sh
python main.py --input "input/video.mp4" --output "output/sheet_music.pdf" --notation-roi 10,18,620,132
```

If the MP4 cannot be opened or decoded, check that your OpenCV installation supports the file's codec. [Report persistent problems on GitHub](https://github.com/CortexFire/YT-Notation-Extract/issues) with the error message, frame dimensions, and any crop coordinates you used.

## Save settings in JSON

Save this as `config.json` in the repository folder to produce a landscape PDF without saving review files.

```json
{
  "input_video": "input/video.mp4",
  "output_pdf": "output/sheet_music.pdf",
  "page_orientation": "landscape",
  "output_debug_files": false
}
```

```sh
python main.py --config config.json
```

Relative paths are resolved from the directory where you run the command. CLI flags override values from the file. Omit `notation_roi` for automatic detection, or set it to an object with `x`, `y`, `width`, and `height` keys. The [config defaults](src/sheet_video_to_pdf/models.py#L36) show the available fields.

## Build the Windows executable

After installing the runtime dependencies, run these commands in PowerShell from the repository folder. The build script uses the Windows Python launcher (`py`).

```powershell
py -m pip install -r requirements-dev.txt
.\scripts\build-windows.ps1
```

Open `dist\SheetVideoToPdf.exe` to use the same prompts as the batch launcher.

## Development

After installing the runtime dependencies, install the development dependencies and run the tests from the repository folder.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```

## License

The repository does not currently include a license.
