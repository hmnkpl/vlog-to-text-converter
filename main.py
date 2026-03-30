import argparse
import sys
import subprocess
import tempfile
import os
import glob
import re
import csv
from datetime import datetime, timedelta
from faster_whisper import WhisperModel

CHUNK_INTERVAL_SECONDS = 300  # 5 minutes

def extract_audio_chunks(input_file: str, output_dir: str):
    print(f"Extracting and chunking audio (interval: {CHUNK_INTERVAL_SECONDS}s)...", file=sys.stderr)
    output_pattern = os.path.join(output_dir, "chunk_%03d.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_file,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-f", "segment",
        "-segment_time", str(CHUNK_INTERVAL_SECONDS),
        output_pattern
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("Audio extraction and chunking complete.", file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Error extracting audio: {e}", file=sys.stderr)
        sys.exit(1)

def parse_start_time(file_path: str) -> datetime:
    filename = os.path.basename(file_path)
    # Search for YYYYMMDDHHMMSS format in the filename (14 digits)
    match = re.search(r"(\d{14})", filename)
    if match:
        time_str = match.group(1)
        try:
            return datetime.strptime(time_str, "%Y%m%d%H%M%S")
        except ValueError:
            pass
            
    # Fallback to file creation time if no valid timestamp in filename
    print(f"Warning: No valid timestamp found in filename '{filename}'. Using file creation time instead.", file=sys.stderr)
    return datetime.fromtimestamp(os.path.getctime(file_path))

def main():
    parser = argparse.ArgumentParser(description="Vlog to Text Converter with chunking and CSV output")
    parser.add_argument("input_path", help="Path to the input video file")
    # Accept both spelling variations seamlessly
    parser.add_argument("--outCsvDir", "--outScvDir", dest="out_csv_dir", help="Directory to save the output CSV file")
    args = parser.parse_args()

    if not os.path.exists(args.input_path):
        print(f"Error: file {args.input_path} does not exist", file=sys.stderr)
        sys.exit(1)

    # Determine start time based on filename
    start_datetime = parse_start_time(args.input_path)
    print(f"Base video start time derived as: {start_datetime.strftime('%Y/%m/%d %H:%M:%S')}", file=sys.stderr)

    # Prepare CSV output if requested
    csv_writer = None
    csv_file = None
    if args.out_csv_dir:
        os.makedirs(args.out_csv_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(args.input_path))[0]
        csv_path = os.path.join(args.out_csv_dir, f"{base_name}.csv")
        # uft-8-sig is used so Excel opens Japanese characters correctly without mangling
        csv_file = open(csv_path, mode='w', encoding='utf-8-sig', newline='')
        csv_writer = csv.writer(csv_file)
        # Write header
        csv_writer.writerow(["再生位置", "時刻", "文字"])
        print(f"Output will be saved to CSV: {csv_path}", file=sys.stderr)

    # Get faster-whisper model settings from environment variables or use defaults
    model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    device = os.getenv("WHISPER_DEVICE", "cpu")

    print(f"Loading WhisperModel: {model_size} ({compute_type}) on {device}...", file=sys.stderr)
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        if csv_file:
            csv_file.close()
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="vlog_chunks_") as temp_dir:
        # Extract audio into chunks in the temporary directory
        extract_audio_chunks(args.input_path, temp_dir)

        # Find all chunks and sort them alphabetically to process in correct order
        chunk_files = sorted(glob.glob(os.path.join(temp_dir, "chunk_*.wav")))
        if not chunk_files:
            print("No audio chunks generated. Please check the input file.", file=sys.stderr)
            if csv_file:
                csv_file.close()
            sys.exit(1)

        print(f"Found {len(chunk_files)} chunks. Starting transcription...", file=sys.stderr)

        try:
            for chunk_idx, chunk_file in enumerate(chunk_files):
                offset_seconds = chunk_idx * CHUNK_INTERVAL_SECONDS
                try:
                    segments, info = model.transcribe(chunk_file, beam_size=5, language="ja")
                    
                    # Iterating over segments starts the transcription
                    for segment in segments:
                        # Absolute playback position for this segment
                        playback_pos = segment.start + offset_seconds
                        # Calculate actual timestamp
                        segment_timestamp = start_datetime + timedelta(seconds=playback_pos)
                        time_str = segment_timestamp.strftime("%Y/%m/%d %H:%M:%S")
                        
                        text = segment.text.strip()
                        
                        # Console output format
                        print(f"[{playback_pos:.2f}s {time_str}] {text}", flush=True)
                        
                        # CSV output format
                        if csv_writer:
                            csv_writer.writerow([f"{playback_pos:.2f}", time_str, text])
                            csv_file.flush()
                            
                except Exception as e:
                    print(f"Error during transcription of chunk {chunk_idx}: {e}", file=sys.stderr)
                    if csv_file:
                        csv_file.close()
                    sys.exit(1)
        finally:
            if csv_file:
                csv_file.close()

if __name__ == "__main__":
    main()
