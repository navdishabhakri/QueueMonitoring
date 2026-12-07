# Run QueueMonitoring

Use Python 3.10 or 3.11 on Windows. Open PowerShell in the project folder.

## First-time setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the extended retail video

```powershell
.\.venv\Scripts\python.exe -m queue_analytics demo
```

This uses the supplied fine-tuned `best.pt` and the full five-minute `retail_extended.mp4`. The submission includes both files. If the video is missing, it downloads automatically. Analysis runs first, then a window opens with both checkout lanes and their statistics.

CPU analysis can take several minutes. Use the playback command below for an immediate demonstration.

**Blue:** waiting area. **Amber:** near counter. **Green inner region:** a person must remain stationary for two seconds before being labelled **AT COUNTER**. Each checkout lane has separate counts. Waiting times cover the observed recording; counter presence does not confirm a payment.

**Space:** pause/resume. **R:** replay. **Q/Esc:** close. Add `--loop` to repeat.

For immediate playback of the included analysed video, without running analysis again:

```powershell
.\.venv\Scripts\python.exe -m queue_analytics demo --play-only
```

The video is saved to `outputs/retail_demo/annotated.mp4`. Customer records, per-lane measurements, and the model hash are saved in the same folder.

## Optional: compare the stock detector

```powershell
.\.venv\Scripts\python.exe -m queue_analytics demo --weights yolov8n.pt --out outputs/retail_baseline
```

The stock detector downloads if needed. This saves its results separately from the fine-tuned demonstration.
