#!/usr/bin/env python3
"""
Cloud VM Processor for YouTube Video Transcription Service

This script runs on a cloud VM to:
1. Listen for messages on a Google Cloud PubSub topic
2. Download YouTube videos and extract audio
3. Split audio into chunks and upload to Google Cloud Storage
4. Send transcription requests to Replicate API
5. Track transcription progress and report status
6. Process transcription results and upload to GCS
"""

import os
import sys
import json
import re
import time
import uuid
import random
import signal
import tempfile
import datetime
import subprocess
import logging
import argparse
import threading
import replicate
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from google.cloud import pubsub_v1
from google.cloud import storage
from http.server import HTTPServer, BaseHTTPRequestHandler
import socketserver

from captions import captions_enabled, fetch_captions, format_upload_date, window_segments
from ytdlp_opts import build_probe_opts, extract_with_bot_check_retry

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Configuration from environment variables
PROJECT_ID = os.environ.get('PROJECT_ID')
SUBSCRIPTION_ID = os.environ.get('SUBSCRIPTION_ID')
BUCKET_NAME = os.environ.get('BUCKET_NAME')
AUDIO_CHUNKS_BUCKET = os.environ.get('AUDIO_CHUNKS_BUCKET', 'rag-widget-audio-chunks')
PROGRESS_TOPIC_ID = os.environ.get('PROGRESS_TOPIC_ID', '')
RESULTS_TOPIC_ID = os.environ.get('RESULTS_TOPIC_ID', '')
MAX_MESSAGES = int(os.environ.get('MAX_MESSAGES', '1'))


def parse_download_concurrency(value, default=2):
    """DOWNLOAD_CONCURRENCY: downloads at once in this process (TRANSCRIPTOR_MEMORY R3). Each download runs yt-dlp
    with a deno JS-challenge solver, so this bounds memory; captions, uploads and transcription are not limited by it."""
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return default, f"DOWNLOAD_CONCURRENCY={value!r} is not a whole number; using {default}"
    if n < 1:
        return default, f"DOWNLOAD_CONCURRENCY={n} is below 1; using {default}"
    return n, None


DOWNLOAD_CONCURRENCY, _download_concurrency_warning = parse_download_concurrency(os.environ.get('DOWNLOAD_CONCURRENCY', '2'))
DOWNLOAD_WAIT_LOG_SECONDS = 60
_download_slots = threading.BoundedSemaphore(DOWNLOAD_CONCURRENCY)
CHUNK_LENGTH_SECONDS = int(os.environ.get('CHUNK_LENGTH_SECONDS', '300'))  # 5 minutes by default
MAX_CONCURRENT_UPLOADS = int(os.environ.get('MAX_CONCURRENT_UPLOADS', '5'))
MAX_CONCURRENT_TRANSCRIPTIONS = int(os.environ.get('MAX_CONCURRENT_TRANSCRIPTIONS', '5'))
OPENAI_WHISPER = os.environ.get('OPENAI_WHISPER', '')
FAST_WHISPER = os.environ.get('FAST_WHISPER', '')
DEFAULT_MODEL_TYPE = os.environ.get('DEFAULT_MODEL_TYPE', 'openai')  # 'openai' or 'fast'
USE_WAV_FORMAT = os.environ.get('USE_WAV_FORMAT', '').lower() in ('true', '1', 'yes')
HTTP_PORT = int(os.environ.get('PORT', '8080'))
METRICS_PORT = int(os.environ.get('METRICS_PORT', '9090'))
# Backstop for requests that skipped rag-widget's quote-time cap (INGEST_MAX_VIDEO_SECONDS).
MAX_VIDEO_DURATION_SECONDS = int(os.environ.get('MAX_VIDEO_DURATION_SECONDS', '14400'))

# Issue #17: a retryable failure is nacked for redelivery until the message's attempt
# reaches this, then it is final (failed + ack). See max_delivery_attempts().
DEFAULT_MAX_DELIVERY_ATTEMPTS = 5
# Request `quality`: standard = captions first, Whisper fallback; whisper = Whisper only.
QUALITIES = ('standard', 'whisper')

# Global service status
service_ready = False
service_healthy = False

class HealthHandler(BaseHTTPRequestHandler):
    """HTTP request handler for health and readiness endpoints"""
    
    def do_GET(self):
        global service_ready, service_healthy
        
        if self.path == '/health':
            # Health check - service is healthy if it can process requests
            if service_healthy:
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "healthy"}).encode())
            else:
                self.send_response(503)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "unhealthy"}).encode())
                
        elif self.path == '/ready':
            # Readiness check - service is ready if it can accept new requests
            if service_ready:
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ready"}).encode())
            else:
                self.send_response(503)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "not ready"}).encode())
                
        else:
            self.send_response(404)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Not found"}).encode())
    
    def log_message(self, format, *args):
        # Override to use our logger instead of printing to stderr
        logger.debug(f"Health endpoint: {format % args}")

def start_health_server():
    """Start the health check HTTP server in a separate thread"""
    global service_ready, service_healthy
    
    try:
        server = HTTPServer(('0.0.0.0', HTTP_PORT), HealthHandler)
        logger.info(f"Health server starting on port {HTTP_PORT}")
        
        # Mark service as healthy once server starts
        service_healthy = True
        
        # Start server in a separate thread
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        
        logger.info(f"Health server running on http://0.0.0.0:{HTTP_PORT}")
        return server
        
    except Exception as e:
        logger.error(f"Failed to start health server: {e}")
        service_healthy = False
        raise

def get_model_info(model_type=None, model_version=None):
    """
    Get model information based on model_type or model_version
    
    Args:
        model_type: Type of model to use ("openai" or "fast")
        model_version: Specific model version (overrides model_type)
        
    Returns:
        Tuple of (model_id, model_version, is_fast_model)
    """
    is_fast_model = False
    
    if model_version:
        # If specific version is provided, use it directly
        model_id = "openai/whisper"  # Default to OpenAI model ID
        # Check if this is the fast model version
        if ":" in FAST_WHISPER and model_version == FAST_WHISPER.split(":", 1)[1]:
            is_fast_model = True
    elif model_type == "fast":
        # Use fast whisper model from env var
        if not FAST_WHISPER or ":" not in FAST_WHISPER:
            raise ValueError("FAST_WHISPER environment variable not properly set")
        model_id, model_version = FAST_WHISPER.split(":", 1)
        is_fast_model = True
    else:
        # Default to OpenAI whisper model from env var
        if not OPENAI_WHISPER or ":" not in OPENAI_WHISPER:
            raise ValueError("OPENAI_WHISPER environment variable not properly set")
        model_id, model_version = OPENAI_WHISPER.split(":", 1)
    
    return model_id, model_version, is_fast_model


# WHISPER_PIN R3: a pinned Replicate version that is disabled or gone fails every call the same way
# (2026-12-17: 422 "Version disabled" on incredibly-fast-whisper), so retrying it only burns the
# budget. It is permanent for that model: the chunk goes once to the other Whisper model instead.
VERSION_UNAVAILABLE_MARKERS = ("version disabled", "version does not exist", "not found")


def is_version_unavailable(error):
    """True for an HTTP 422 from Replicate saying the pinned version is disabled or does not exist."""
    message = str(error)
    if getattr(error, "status", None) != 422 and not re.search(r"\b422\b", message):
        return False
    lowered = message.lower()
    return any(marker in lowered for marker in VERSION_UNAVAILABLE_MARKERS)


_version_unavailable_logged = set()
_version_unavailable_lock = threading.Lock()


def log_version_unavailable(model_id, version_id):
    """One ERROR line per process and pin, the line the usage watch names (WHISPER_PIN R3, R6)."""
    with _version_unavailable_lock:
        if (model_id, version_id) in _version_unavailable_logged:
            return False
        _version_unavailable_logged.add((model_id, version_id))
    logger.error(f"whisper_version_disabled model={model_id} version={version_id[:12]}")
    return True


def whisper_input(is_fast_model, audio_url, language):
    """Each model gets the inputs its own schema names, so nothing relies on unknown keys being ignored."""
    if is_fast_model:
        # vaibhavs10/incredibly-fast-whisper: audio, batch_size, diarise_audio, hf_token, language, task, timestamp
        return {"audio": audio_url, "language": language, "task": "transcribe", "timestamp": "chunk"}
    return {
        "audio": audio_url,
        "language": language,
        "translate": False,
        "temperature": 0,
        "transcription": "srt",  # SRT, for the timestamps parse_srt reads
    }


def check_whisper_pins():
    """
    Startup self-check (WHISPER_PIN R3): look up both pinned versions, so a dead pin is named in the
    log at boot instead of at the next caption-less video. A version Replicate reports missing or
    disabled logs the whisper_version_disabled ERROR line; a failure of the check itself (network,
    auth) is a WARN. Never fatal.
    """
    for name, pin in (("FAST_WHISPER", FAST_WHISPER), ("OPENAI_WHISPER", OPENAI_WHISPER)):
        if ":" not in pin:
            logger.warning(f"whisper pin check: {name} is not set")
            continue
        model_id, version_id = pin.split(":", 1)
        try:
            replicate.models.get(model_id).versions.get(version_id)
            logger.info(f"whisper pin check: {name} {model_id}:{version_id[:12]} is available")
        except Exception as e:
            if getattr(e, "status", None) in (404, 410, 422) or is_version_unavailable(e):
                log_version_unavailable(model_id, version_id)
            else:
                first_line = str(e).strip().splitlines()[0] if str(e).strip() else ""
                logger.warning(f"whisper pin check: could not check {name} ({type(e).__name__}: {first_line}); continuing")


def summarize_download_error(stderr):
    """
    Pick the meaningful line from the downloader's stderr for the user-facing error.

    stderr starts with unrelated warnings (e.g. yt-dlp's Python 3.10 deprecation
    notice), so reporting it verbatim showed users "Deprecated Feature: ..." instead
    of the real cause.
    """
    lines = [line.strip() for line in (stderr or '').splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith('ERROR:')]
    if errors:
        return errors[-1]
    return lines[-1] if lines else 'unknown download error'


def download_with_slot(video_url, output_dir):
    """download_video, at most DOWNLOAD_CONCURRENCY at once; one INFO line when the wait for a slot passes 60 s."""
    waited_from = time.monotonic()
    if not _download_slots.acquire(timeout=DOWNLOAD_WAIT_LOG_SECONDS):
        logger.info(f"download_slot_wait waiting over {DOWNLOAD_WAIT_LOG_SECONDS}s for one of {DOWNLOAD_CONCURRENCY} "
                    f"download slots: {video_url}")
        _download_slots.acquire()
        logger.info(f"Download slot free after {time.monotonic() - waited_from:.0f}s: {video_url}")
    try:
        return download_video(video_url, output_dir)
    finally:
        _download_slots.release()


def download_video(video_url, output_dir):
    """
    Download video using yt-dlp and return the audio path
    
    Args:
        video_url: URL of the video to download
        output_dir: Directory to save audio files
        
    Returns:
        Tuple of (audio_path, desc_path)
    """
    logger.info(f"Downloading video: {video_url} to {output_dir}")
    
    # Use the Python executable running this script
    python_executable = sys.executable
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yt-dlp-aduio-processor-v1.py")
    
    command = [
        python_executable, script_path,
        video_url,
        "--output", output_dir
    ]
    
    try:
        result = subprocess.run(command, capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error(f"Error downloading video: {result.stderr}")
            raise Exception(f"Failed to download video: {summarize_download_error(result.stderr)}")
        
        # Find the downloaded audio file
        audio_files = [f for f in os.listdir(output_dir) if f.endswith('.mp3')]
        if not audio_files:
            raise Exception("No audio file found after download")
        
        audio_path = os.path.join(output_dir, audio_files[0])
        desc_path = os.path.join(output_dir, os.path.splitext(audio_files[0])[0] + '.txt')
        
        if not os.path.exists(desc_path):
            # Create empty description file if not exists
            with open(desc_path, 'w') as f:
                f.write(f"Title: {os.path.splitext(audio_files[0])[0]}\n\n")
            logger.warning(f"No description file found, created an empty one: {desc_path}")
        
        return audio_path, desc_path
        
    except Exception as e:
        logger.error(f"Error in download_video: {e}")
        raise

def get_audio_duration(audio_path):
    """
    Get the duration of an audio file in seconds
    
    Args:
        audio_path: Path to the audio file
        
    Returns:
        Duration in seconds (float)
    """
    try:
        cmd = [
            "ffprobe", 
            "-v", "error", 
            "-show_entries", "format=duration", 
            "-of", "default=noprint_wrappers=1:nokey=1", 
            audio_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return float(result.stdout.strip())
    except Exception as e:
        logger.error(f"Error getting audio duration: {e}")
        return 0

def split_audio(audio_path, output_dir, chunk_length=300, use_wav=False):
    """
    Split audio into chunks
    
    Args:
        audio_path: Path to the audio file
        output_dir: Directory to save chunks
        chunk_length: Length of each chunk in seconds
        use_wav: Whether to use WAV format (better for API compatibility)
        
    Returns:
        List of chunk paths
    """
    logger.info(f"Splitting audio {audio_path} into {chunk_length}s chunks")
    
    # Create a directory for chunks if it doesn't exist
    chunks_dir = os.path.join(output_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)
    
    # Get total audio duration
    total_length = get_audio_duration(audio_path)
    num_chunks = int((total_length + chunk_length - 1) / chunk_length)  # Ceiling division
    
    # Determine output format
    output_ext = "wav" if use_wav else "mp3"
    logger.info(f"Using {output_ext.upper()} format for audio chunks")
    
    chunk_paths = []
    for i in range(num_chunks):
        start = i * chunk_length
        
        # For the last chunk, make sure we don't go past the end
        duration = min(chunk_length, total_length - start)
        
        # If duration <= 0, no more valid chunks left
        if duration <= 0:
            break
        
        chunk_output = os.path.join(chunks_dir, f"audio-chunk-{i:03d}.{output_ext}")
        
        # ffmpeg command to slice audio
        if use_wav:
            # For WAV, we need to decode and re-encode (can't use copy codec)
            cmd = [
                "ffmpeg",
                "-y",  # overwrite
                "-i", audio_path,
                "-ss", str(start),
                "-t", str(chunk_length),
                "-acodec", "pcm_s16le",  # Standard 16-bit PCM WAV format
                "-ar", "16000",          # 16kHz sample rate (good for speech)
                "-ac", "1",              # Mono channel
                chunk_output
            ]
        else:
            # For MP3, use re-encoding instead of copy to ensure proper chunking
            cmd = [
                "ffmpeg",
                "-y",  # overwrite
                "-i", audio_path,
                "-ss", str(start),
                "-t", str(chunk_length),
                "-acodec", "libmp3lame",  # Use MP3 encoding
                "-ar", "44100",           # Standard audio rate
                "-ab", "128k",            # Bitrate
                chunk_output
            ]
        
        # Run ffmpeg and capture output for error logging
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Failed to create chunk: {chunk_output}")
            logger.error(f"FFmpeg error: {result.stderr}")
        
        if os.path.exists(chunk_output):
            chunk_info = {
                "path": chunk_output,
                "start_time": start,
                "duration": duration,
                "id": i
            }
            chunk_paths.append(chunk_info)
        else:
            logger.error(f"Failed to create chunk: {chunk_output}")
    
    logger.info(f"Created {len(chunk_paths)} audio chunks")
    return chunk_paths

def upload_to_gcs(file_path, bucket_name, destination_blob_name):
    """
    Upload a file to Google Cloud Storage
    
    Args:
        file_path: Path to the file to upload
        bucket_name: Name of the bucket
        destination_blob_name: Name of the destination blob
        
    Returns:
        Public URL of the uploaded file
    """
    try:
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(destination_blob_name)
        
        # Upload the file
        blob.upload_from_filename(file_path)

        logger.info(f"File {file_path} uploaded to gs://{bucket_name}/{destination_blob_name}")
        # The prod buckets use uniform bucket-level access (UBLA), which rejects legacy
        # per-object ACLs (blob.make_public). Return a time-limited V4 signed URL instead —
        # works without public access and is signed locally via the mounted SA key.
        return blob.generate_signed_url(
            version="v4",
            expiration=datetime.timedelta(hours=6),
            method="GET",
        )
        
    except Exception as e:
        logger.error(f"Error uploading to GCS: {e}")
        raise

def upload_chunks(chunks, bucket_name, message_id):
    """
    Upload audio chunks to Google Cloud Storage
    
    Args:
        chunks: List of chunk info dictionaries
        bucket_name: Name of the GCS bucket
        message_id: ID of the message for creating folder structure
        
    Returns:
        List of updated chunk info dictionaries with GCS URLs
    """
    logger.info(f"Uploading {len(chunks)} chunks to GCS")
    
    # Create a ThreadPoolExecutor to upload chunks in parallel
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_UPLOADS) as executor:
        futures = []
        
        for chunk in chunks:
            chunk_path = chunk["path"]
            file_name = os.path.basename(chunk_path)
            destination_blob_name = f"{message_id}/chunks/{file_name}"
            
            # Submit upload task to executor
            future = executor.submit(
                upload_to_gcs, 
                chunk_path, 
                bucket_name,
                destination_blob_name
            )
            futures.append((future, chunk))
        
        # Collect results and update chunk info
        for future, chunk in futures:
            try:
                chunk["gcs_url"] = future.result()
            except Exception as e:
                logger.error(f"Error uploading chunk {chunk['path']}: {e}")
                # Mark chunk as failed
                chunk["upload_failed"] = True
    
    # Count successful uploads
    successful_uploads = sum(1 for chunk in chunks if "gcs_url" in chunk and not chunk.get("upload_failed", False))
    logger.info(f"Successfully uploaded {successful_uploads} of {len(chunks)} chunks")
    
    return chunks

# Replicate throttles prediction creation aggressively — as low as 6 requests/minute
# when the account's credit balance falls below $5. That is a transient condition and
# deserves a far more patient retry budget than a genuine API error.
THROTTLE_MARKERS = ("429", "throttled", "rate limit")


def is_throttle_error(message):
    """True when a Replicate exception is rate limiting rather than a real failure."""
    lowered = message.lower()
    return any(marker in lowered for marker in THROTTLE_MARKERS)


# Throttled Replicate responses since start. Throttling is the visible symptom of a low
# credit balance; there is no /metrics endpoint, so the running total goes in the log line.
replicate_throttled_total = 0
_throttle_lock = threading.Lock()


def record_replicate_throttle():
    global replicate_throttled_total
    with _throttle_lock:
        replicate_throttled_total += 1
        return replicate_throttled_total


def throttle_backoff_seconds(message, attempt):
    """
    Seconds to wait before retrying a throttled request.

    Prefers the server's own hint ("Your rate limit resets in ~5s") and otherwise backs
    off exponentially. The jitter matters: without it the concurrent transcription
    workers retry in lockstep and keep colliding on the same 1-per-10s slot.
    """
    match = re.search(r"resets? in ~?(\d+(?:\.\d+)?)\s*s", message, re.IGNORECASE)
    if match:
        base = float(match.group(1)) + 1.0
    else:
        base = min(60.0, 5.0 * (2 ** (attempt - 1)))
    return base + random.uniform(0, 0.5 * base)


def transcribe_chunk_replicate(chunk_info, model_type=None, model_version=None):
    """
    Transcribe a single audio chunk using Replicate API
    
    Args:
        chunk_info: Dictionary with chunk information
        model_type: Type of model to use ("openai" or "fast")
        model_version: Specific model version (overrides model_type)
        
    Returns:
        Transcription result dictionary
    """
    gcs_url = chunk_info.get("gcs_url")
    if not gcs_url:
        logger.error(f"Chunk {chunk_info['id']} has no GCS URL")
        return None
        
    # Get model info
    model_id, version_id, is_fast_model = get_model_info(model_type, model_version)
    
    # Set language based on model type
    language = "english" if is_fast_model else "auto"
    
    logger.info(f"Transcribing chunk {chunk_info['id']} with model {model_id}:{version_id}")
    logger.info(f"URL: {gcs_url}")
    
    # Maximum retries for genuine API errors
    max_retries = int(os.environ.get("TRANSCRIBE_MAX_RETRIES", "3"))
    retry_delay = 5  # seconds

    # Throttling gets its own, much larger budget. The old policy (3 attempts, 5s then
    # 10s) gave up after ~15s — nowhere near long enough to outlast a 6-per-minute cap,
    # so whole batches were silently reduced to empty transcripts.
    max_throttle_retries = int(os.environ.get("TRANSCRIBE_MAX_THROTTLE_RETRIES", "12"))

    attempt = 0
    throttle_attempts = 0
    switched_model = False

    # Try to call Replicate API with retries
    while True:
        try:
            output = replicate.run(
                f"{model_id}:{version_id}",
                input=whisper_input(is_fast_model, gcs_url, language)
            )
            
            # Handle different response formats based on model type
            segments = []
            
            if is_fast_model:
                # Fast Whisper model returns different format with timestamp chunks
                logger.info(f"Processing Fast Whisper response format for chunk {chunk_info['id']}")
                logger.info(f"Response type: {type(output)}")
                
                # Log the raw response structure for diagnostics
                if isinstance(output, dict):
                    logger.info(f"Fast Whisper output keys: {list(output.keys())}")
                    # Output part of the text to help debug
                    if 'output' in output and isinstance(output['output'], dict) and 'text' in output['output']:
                        text_sample = output['output']['text'][:200] if output['output']['text'] else "EMPTY TEXT"
                        logger.info(f"Text sample: {text_sample}...")
                    # Additional diagnostic info
                    if 'logs' in output:
                        logger.info(f"Response logs: {output['logs'][:200]}...")
                
                try:
                    # DIRECT FORMAT FROM LOGS: Fast Whisper output keys: ['chunks', 'text']
                    # This is a special case for vaibhavs10/incredibly-fast-whisper model
                    if isinstance(output, dict) and 'chunks' in output and 'text' in output:
                        logger.info("Detected direct format from incredibly-fast-whisper model")
                        # Use the full text as fallback
                        full_text = output['text'].strip()
                        logger.info(f"Full text from output (sample): {full_text[:100]}...")
                        
                        chunks_data = output['chunks']
                        logger.info(f"Found {len(chunks_data)} chunks in direct Fast Whisper response")
                        
                        # Log sample chunks
                        for i, chunk in enumerate(chunks_data[:3]):
                            logger.info(f"Direct chunk {i} data: {chunk}")
                        
                        processed_chunks = 0
                        for chunk in chunks_data:
                            # Most probably the format is {'text': '...', 'timestamp': [start, end]}
                            if 'text' in chunk and 'timestamp' in chunk and len(chunk['timestamp']) == 2:
                                start_time = float(chunk['timestamp'][0]) + chunk_info["start_time"]
                                end_time = float(chunk['timestamp'][1]) + chunk_info["start_time"]
                                text = chunk['text'].strip()
                                
                                segments.append({
                                    "start": start_time,
                                    "end": end_time,
                                    "text": text
                                })
                                processed_chunks += 1
                        
                        logger.info(f"Successfully processed {processed_chunks} chunks from direct Fast Whisper")
                        
                        # If no chunks were processed but we have the full text, use it
                        if processed_chunks == 0 and full_text:
                            logger.info("Using full text as one segment since no chunks were processed")
                            segments.append({
                                "start": chunk_info["start_time"],
                                "end": chunk_info["start_time"] + chunk_info["duration"],
                                "text": full_text
                            })
                    # Standard nested output format
                    elif isinstance(output, dict) and 'output' in output:
                        output_content = output['output']
                        logger.info(f"Output content type: {type(output_content)}")
                        
                        if isinstance(output_content, dict):
                            # Check if we have chunks with timestamps
                            if 'chunks' in output_content:
                                chunks_data = output_content['chunks']
                                logger.info(f"Found {len(chunks_data)} chunks in Fast Whisper response")
                                
                                for i, chunk in enumerate(chunks_data[:3]):  # Log first 3 chunks for sample
                                    logger.info(f"Chunk {i} data: {chunk}")
                                
                                processed_chunks = 0
                                for chunk in chunks_data:
                                    try:
                                        if ('text' in chunk and 'timestamp' in chunk and 
                                            len(chunk['timestamp']) == 2 and 
                                            chunk['timestamp'][0] is not None and 
                                            chunk['timestamp'][1] is not None):
                                            
                                            start_time = float(chunk['timestamp'][0]) + chunk_info["start_time"]
                                            end_time = float(chunk['timestamp'][1]) + chunk_info["start_time"]
                                            text = chunk['text'].strip()
                                            
                                            segments.append({
                                                "start": start_time,
                                                "end": end_time,
                                                "text": text
                                            })
                                            processed_chunks += 1
                                        elif 'text' in chunk:
                                            # Handle chunks with missing/invalid timestamps
                                            # Use the chunk_info start_time and an estimated duration
                                            logger.warning(f"Chunk has invalid timestamp: {chunk.get('timestamp')}, using default timing")
                                            text = chunk['text'].strip()
                                            
                                            # Calculate approximate duration based on text length
                                            approx_duration = len(text.split()) * 0.5  # ~0.5 seconds per word
                                            
                                            segments.append({
                                                "start": chunk_info["start_time"],
                                                "end": chunk_info["start_time"] + approx_duration,
                                                "text": text
                                            })
                                            processed_chunks += 1
                                    except (ValueError, TypeError) as e:
                                        logger.warning(f"Error processing chunk: {str(e)}, skipping")
                                
                                logger.info(f"Successfully processed {processed_chunks} chunks from Fast Whisper")
                            else:
                                # No chunks, use full text as one segment
                                if 'text' in output_content:
                                    text = output_content['text'].strip()
                                    logger.info(f"No chunks found, using full text: {text[:50]}...")
                                    segments.append({
                                        "start": chunk_info["start_time"],
                                        "end": chunk_info["start_time"] + chunk_info["duration"],
                                        "text": text
                                    })
                                    logger.info("Created one segment from full text")
                                else:
                                    logger.error("No 'text' field found in output_content")
                        else:
                            # If output_content is a string, treat it as the text
                            if isinstance(output_content, str):
                                text = output_content.strip()
                                logger.info(f"Output is direct string: {text[:50]}...")
                                segments.append({
                                    "start": chunk_info["start_time"],
                                    "end": chunk_info["start_time"] + chunk_info["duration"],
                                    "text": text
                                })
                                logger.info("Created one segment from string output")
                    elif isinstance(output, str):
                        # Handle case where output is directly a string
                        text = output.strip()
                        logger.info(f"Output is directly a string: {text[:50]}...")
                        segments.append({
                            "start": chunk_info["start_time"],
                            "end": chunk_info["start_time"] + chunk_info["duration"],
                            "text": text
                        })
                        logger.info("Created one segment from direct string output")
                except Exception as parsing_error:
                    logger.error(f"Error parsing Fast Whisper output: {parsing_error}")
                    
                    # Log the structure of the output without the full content
                    if isinstance(output, dict):
                        keys = list(output.keys())
                        logger.error(f"Output keys: {keys}")
                        if 'chunks' in output:
                            chunk_count = len(output['chunks'])
                            logger.error(f"Found {chunk_count} chunks, first few have issues")
                    else:
                        logger.error(f"Output type: {type(output)}")
                    
                    # Make a best effort to extract text from whatever we have
                    try:
                        if isinstance(output, dict):
                            if 'output' in output and isinstance(output['output'], dict) and 'text' in output['output']:
                                text = output['output']['text'].strip()
                                logger.info(f"Recovered text from error: {text[:50]}...")
                                segments.append({
                                    "start": chunk_info["start_time"],
                                    "end": chunk_info["start_time"] + chunk_info["duration"],
                                    "text": text
                                })
                                logger.info("Created recovery segment")
                    except Exception as recovery_error:
                        logger.error(f"Failed to recover text: {recovery_error}")
                
                logger.info(f"Final segments count from Fast Whisper: {len(segments)}")
            else:
                # Standard OpenAI Whisper model returns SRT format
                if isinstance(output, dict):
                    srt_content = output.get("transcription", "")
                elif isinstance(output, str):
                    srt_content = output
                else:
                    logger.warning(f"Unexpected response type: {type(output)}")
                    srt_content = str(output) if output else ""
                
                # Parse SRT and adjust timestamps
                segments = parse_srt(srt_content, chunk_info["start_time"])
            
            # Create result object
            result = {
                "chunk_id": chunk_info["id"],
                "start_time": chunk_info["start_time"],
                "duration": chunk_info["duration"],
                "segments": segments,
                "transcript_text": " ".join([seg["text"] for seg in segments])
            }
            
            return result
            
        except Exception as e:
            message = str(e)

            # A disabled or missing version: no retry on it; once on the other model (WHISPER_PIN R3).
            # is_fast_model picks that model's inputs and its parser branch on the next pass.
            # Every unavailable pin is named (once per process), the second one too; the switch happens once.
            version_unavailable = is_version_unavailable(e)
            if version_unavailable:
                log_version_unavailable(model_id, version_id)
            if version_unavailable and not switched_model:
                failed_pin = f"{model_id}:{version_id[:12]}"
                try:
                    model_id, version_id, is_fast_model = get_model_info("openai" if is_fast_model else "fast")
                except ValueError as config_error:
                    logger.error(f"Chunk {chunk_info['id']}: {failed_pin} is unavailable and there is no other Whisper model: {config_error}")
                    return {
                        "chunk_id": chunk_info["id"],
                        "start_time": chunk_info["start_time"],
                        "duration": chunk_info["duration"],
                        "error": message,
                        "failed": True
                    }
                language = "english" if is_fast_model else "auto"
                switched_model = True
                attempt = 0
                max_retries = 1  # the other model gets one attempt; throttle waits still apply
                logger.warning(f"Chunk {chunk_info['id']}: {failed_pin} is unavailable; retrying once on {model_id}:{version_id[:12]}")
                continue

            throttled = is_throttle_error(message)
            if throttled:
                throttled_total = record_replicate_throttle()

            # Rate limiting is transient — wait it out WITHOUT consuming the error budget.
            if throttled and throttle_attempts < max_throttle_retries:
                throttle_attempts += 1
                wait_seconds = throttle_backoff_seconds(message, throttle_attempts)
                logger.warning(
                    f"Chunk {chunk_info['id']} throttled by Replicate "
                    f"(throttle retry {throttle_attempts}/{max_throttle_retries}); "
                    f"waiting {wait_seconds:.1f}s; replicate_throttled_total={throttled_total} "
                    f"(Replicate throttles accounts below $5 credit; check the balance)"
                )
                time.sleep(wait_seconds)
                continue

            attempt += 1
            logger.error(f"Error transcribing chunk {chunk_info['id']} (attempt {attempt}/{max_retries}): {e}")
            if attempt < max_retries:
                logger.info(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                retry_delay *= 2  # Exponential backoff
            else:
                logger.error(f"Failed after {max_retries} attempts")
                return {
                    "chunk_id": chunk_info["id"],
                    "start_time": chunk_info["start_time"],
                    "duration": chunk_info["duration"],
                    "error": str(e),
                    "failed": True
                }

def parse_srt(srt_content, time_offset=0):
    """
    Parse SRT content and adjust timestamps
    
    Args:
        srt_content: SRT formatted string
        time_offset: Time offset in seconds to add to all timestamps
        
    Returns:
        List of segment dictionaries with start, end, and text
    """
    segments = []
    lines = srt_content.split('\n')
    i = 0
    
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        
        # Try to parse sequence number
        try:
            int(lines[i].strip())  # Just check if it's a number
            i += 1
            
            # Parse timestamp line
            if i < len(lines):
                timestamp_line = lines[i].strip()
                import re
                timestamp_match = re.match(r'(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})', timestamp_line)
                
                if timestamp_match:
                    start_time_str, end_time_str = timestamp_match.groups()
                    
                    # Convert timestamp to seconds
                    def srt_time_to_seconds(time_str):
                        h, m, s = time_str.split(':')
                        s, ms = s.split(',')
                        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
                    
                    start_time = srt_time_to_seconds(start_time_str) + time_offset
                    end_time = srt_time_to_seconds(end_time_str) + time_offset
                    
                    i += 1
                    
                    # Collect text lines
                    text_lines = []
                    while i < len(lines) and lines[i].strip():
                        text_lines.append(lines[i].strip())
                        i += 1
                    
                    text = " ".join(text_lines)
                    
                    segments.append({
                        "start": start_time,
                        "end": end_time,
                        "text": text
                    })
            else:
                i += 1
        except:
            # Skip this line if it's not a valid sequence number
            i += 1
    
    return segments

def transcribe_chunks_parallel(chunks, model_type=None, model_version=None):
    """
    Transcribe chunks in parallel using Replicate API
    
    Args:
        chunks: List of chunk info dictionaries
        model_type: Type of model to use ("openai" or "fast")
        model_version: Specific model version (overrides model_type)
        
    Returns:
        List of transcription results
    """
    logger.info(f"Transcribing {len(chunks)} chunks in parallel with max concurrency {MAX_CONCURRENT_TRANSCRIPTIONS}")
    
    results = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_TRANSCRIPTIONS) as executor:
        futures = []
        
        for chunk in chunks:
            # Skip chunks that failed to upload
            if chunk.get("upload_failed", False):
                logger.warning(f"Skipping chunk {chunk['id']} due to upload failure")
                continue
                
            future = executor.submit(
                transcribe_chunk_replicate,
                chunk,
                model_type,
                model_version
            )
            futures.append((future, chunk))
        
        # Track progress
        completed = 0
        total = len(futures)
        
        for future, chunk in futures:
            try:
                result = future.result()
                if result:
                    results.append(result)
                    
                # Update progress
                completed += 1
                progress = int((completed / total) * 100)
                logger.info(f"Transcription progress: {progress}% ({completed}/{total} chunks)")
                
            except Exception as e:
                logger.error(f"Error getting transcription result for chunk {chunk['id']}: {e}")
    
    # Sort results by chunk_id to maintain order
    results.sort(key=lambda x: x.get("chunk_id", 0))
    return results

def combine_transcription_results(results, video_info):
    """
    Combine transcription results into a single document
    
    Args:
        results: List of transcription results
        video_info: Dictionary with video metadata
        
    Returns:
        Combined transcript document
    """
    logger.info(f"Combining transcription results: {len(results)} chunks to process")
    logger.info(f"Video info: {video_info}")
    
    # Debug log of results structure
    for i, result in enumerate(results[:3]):  # Log first 3 results as sample
        logger.info(f"Result {i} structure: {list(result.keys())}")
        if 'segments' in result:
            logger.info(f"Result {i} has {len(result['segments'])} segments")
            if result['segments']:
                logger.info(f"First segment sample: {result['segments'][0]}")
        else:
            logger.info(f"Result {i} has NO segments!")
    
    # First, sort results by start_time to ensure proper order
    results.sort(key=lambda x: x.get("start_time", 0))
    
    # Combine all segments
    all_segments = []
    for result in results:
        if not result.get("failed", False) and "segments" in result:
            all_segments.extend(result["segments"])
    
    logger.info(f"Combined {len(all_segments)} segments from all results")
    
    # If no segments were found, let's attempt to create segments from transcript_text
    if not all_segments:
        logger.warning("No segments found in results, attempting to create segments from transcript_text")
        for result in results:
            if not result.get("failed", False) and "transcript_text" in result:
                # Create a single segment for this chunk
                all_segments.append({
                    "start": result.get("start_time", 0),
                    "end": result.get("start_time", 0) + result.get("duration", 300),
                    "text": result["transcript_text"]
                })
        logger.info(f"Created {len(all_segments)} fallback segments from transcript_text")
    
    # Still no segments? Log the entire results for debugging
    if not all_segments:
        logger.error(f"Still no segments after fallback, dumping results:")
        for i, result in enumerate(results):
            logger.error(f"Full Result {i}: {result}")
    
    return window_segments(all_segments, video_info)

def extract_video_id(video_url):
    """
    Extract video ID from YouTube URL
    
    Args:
        video_url: YouTube URL
        
    Returns:
        Video ID as string
    """
    video_id = None
    if video_url:
        # For youtube.com URLs
        if 'youtube.com' in video_url:
            if 'v=' in video_url:
                url_parts = video_url.split("v=")
                if len(url_parts) > 1:
                    video_id = url_parts[1].split("&")[0]
        # For youtu.be URLs
        elif 'youtu.be' in video_url:
            parsed_url = urlparse(video_url)
            video_id = parsed_url.path.lstrip('/')
    
    return video_id

def publish_progress(message_id, video_url, status, progress_percent,
                    current_stage, stage_progress_percent,
                    start_time, error=None, db_video_id=None,
                    final=True, attempt=None, attempt_limit=None):
    """
    Publish progress update to Pub/Sub

    Args:
        message_id: Original message ID
        video_url: YouTube video URL
        status: Status message
        progress_percent: Overall progress percentage
        current_stage: Current processing stage
        stage_progress_percent: Progress percentage of current stage
        start_time: Processing start time
        error: Error message, if any
        db_video_id: DB UUID from request payload (echoed as video_id when present)
        final: False only on a retryable failure that will be redelivered (issue #17); the
            API service refunds a failed video only when this is true
        attempt, attempt_limit: the delivery attempt of a failure and the attempt budget, sent as
            attempt / max_attempts and added only when not None
    """
    if not PROGRESS_TOPIC_ID:
        logger.info("Progress reporting disabled (PROGRESS_TOPIC_ID not set)")
        return

    logger.info(f"Preparing progress update: {current_stage} at {progress_percent}%")

    try:
        publisher = pubsub_v1.PublisherClient()
        topic_path = publisher.topic_path(PROJECT_ID, PROGRESS_TOPIC_ID)

        # Use DB UUID if available, fall back to YouTube ID for legacy/manual/demo requests
        video_id = db_video_id if db_video_id else extract_video_id(video_url)
        
        processing_time_seconds = int(time.time() - start_time)
        
        # Calculate estimated time remaining
        estimated_time_remaining = 0
        if progress_percent > 0 and progress_percent < 100:
            estimated_time_remaining = int((processing_time_seconds / progress_percent) * 
                                    (100 - progress_percent))
        
        # Construct progress message
        progress_message = {
            "message_id": message_id,
            "video_url": video_url,
            "video_id": video_id,
            "status": status,
            "progress_percent": progress_percent,
            "current_stage": current_stage,
            "stage_progress_percent": stage_progress_percent,
            "processing_time_seconds": processing_time_seconds,
            "estimated_time_remaining_seconds": estimated_time_remaining,
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "error": error,
            "final": final
        }
        for key, value in (("attempt", attempt), ("max_attempts", attempt_limit)):
            if value is not None:
                progress_message[key] = value
        
        # Publish message
        message_json = json.dumps(progress_message)
        future = publisher.publish(topic_path, data=message_json.encode('utf-8'))
        pub_message_id = future.result()
        
        # Log at INFO level so it appears in standard logs
        logger.info(f"Published progress update to {PROGRESS_TOPIC_ID}: status={status}, stage={current_stage}, progress={progress_percent}%")
        # Keep the detailed debug log for troubleshooting if needed
        logger.debug(f"Full progress message: {progress_message}")
        
    except Exception as e:
        logger.error(f"Error publishing progress update: {e}")

def publish_completion_result(message_id, video_url, status, transcript_location=None, error=None, db_video_id=None,
                              correlation=None, transcript_source=None, language=None, duration_seconds=None,
                              title=None, channel_title=None):
    """
    Publish completion result to the results topic for memory import processing

    Args:
        message_id: Original message ID
        video_url: YouTube video URL
        status: 'completed' or 'failed'
        transcript_location: GCS path to transcript JSON file (for successful completions)
        error: Error message (for failed completions)
        db_video_id: DB UUID from request payload (echoed as video_id when present)
        correlation: Publisher's routing context, echoed back unchanged when present
        transcript_source: 'captions' or 'whisper' (T2)
        language: transcript language: caption track language, else the request's
        duration_seconds, title, channel_title: video metadata from yt-dlp
        The T2 fields are added only when not None, so legacy consumers see the old shape.
    """
    if not RESULTS_TOPIC_ID:
        logger.info("Results publishing disabled (RESULTS_TOPIC_ID not set)")
        return

    logger.info(f"Publishing completion result: status={status}, location={transcript_location}")

    try:
        publisher = pubsub_v1.PublisherClient()
        topic_path = publisher.topic_path(PROJECT_ID, RESULTS_TOPIC_ID)

        # Use DB UUID if available, fall back to YouTube ID for legacy/manual/demo requests
        video_id = db_video_id if db_video_id else extract_video_id(video_url)
        
        # Construct completion message
        completion_message = {
            "message_id": message_id,
            "video_id": video_id,
            "video_url": video_url,
            "status": status,
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            # A completion result is only ever published for a terminal outcome (issue #17)
            "final": True
        }
        
        # Add transcript location for successful completions
        if status == "completed" and transcript_location:
            completion_message["transcript_location"] = transcript_location
        
        # Add error for failed completions
        if status == "failed" and error:
            completion_message["error"] = error

        if correlation:
            completion_message["correlation"] = correlation

        for key, value in (("transcript_source", transcript_source), ("language", language),
                           ("duration_seconds", duration_seconds), ("title", title),
                           ("channel_title", channel_title)):
            if value is not None:
                completion_message[key] = value
        
        # Publish message
        message_json = json.dumps(completion_message)
        future = publisher.publish(topic_path, data=message_json.encode('utf-8'))
        pub_message_id = future.result()
        
        logger.info(f"Published completion result to {RESULTS_TOPIC_ID}: status={status}, video_id={video_id}")
        logger.debug(f"Full completion message: {completion_message}")
        
    except Exception as e:
        logger.error(f"Error publishing completion result: {e}")

def delete_gcs_chunks(bucket_name, message_id):
    """
    Delete audio chunks from GCS after successful transcription
    
    Args:
        bucket_name: Name of the GCS bucket
        message_id: ID of the message for identifying folder structure
        
    Returns:
        Number of deleted blobs
    """
    try:
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        
        # List all blobs in the chunks directory
        prefix = f"{message_id}/chunks/"
        blobs = list(bucket.list_blobs(prefix=prefix))
        
        if not blobs:
            logger.warning(f"No audio chunks found to delete in gs://{bucket_name}/{prefix}")
            return 0
            
        logger.info(f"Deleting {len(blobs)} audio chunks from gs://{bucket_name}/{prefix}")
        
        # Delete blobs in batches
        deleted_count = 0
        for blob in blobs:
            try:
                blob.delete()
                deleted_count += 1
            except Exception as blob_error:
                logger.warning(f"Failed to delete blob {blob.name}: {blob_error}")
        
        logger.info(f"Successfully deleted {deleted_count} audio chunks")
        return deleted_count
        
    except Exception as e:
        logger.error(f"Error deleting audio chunks: {e}")
        # Don't raise the exception to avoid failing the whole process
        return 0

def upload_results(result_file_path, bucket_name, message_id):
    """
    Upload final results to GCS
    
    Args:
        result_file_path: Path to the result file
        bucket_name: Name of the GCS bucket
        message_id: ID of the message for creating folder structure
        
    Returns:
        Public URL of the uploaded file
    """
    try:
        file_name = os.path.basename(result_file_path)
        destination_blob_name = f"{message_id}/results/{file_name}"
        
        # Upload to GCS
        result_url = upload_to_gcs(result_file_path, bucket_name, destination_blob_name)
        logger.info(f"Uploaded results to {result_url}")
        
        return result_url
        
    except Exception as e:
        logger.error(f"Error uploading results: {e}")
        raise

class NonRetryableError(RuntimeError):
    """A failure redelivery cannot fix: the message is acked after the failed completion."""


BOT_CHECK_MARKERS = ("not a bot",)

# YouTube/yt-dlp failures no retry or redelivery can fix: the video itself is gated,
# gone or blocked. Matched case-insensitively with typographic apostrophes folded.
PERMANENT_FAILURE_MARKERS = (
    "confirm your age",                                  # age gate: needs a signed-in adult account
    "private video",
    "this video has been removed",                       # policy / uploader removal
    "account associated with this video has been terminated",
    "this video is no longer available",
    "members-only",                                      # "Join this channel to get access to members-only content"
    "available to this channel's members",
    "available in your country",                         # geo-blocked: "...not (made this video) available in your country"
    "not available from your location",                  # geo-blocked (yt-dlp GeoRestrictedError)
    "video unavailable",
)
# Wording that looks permanent but is YouTube throttling this IP/session: keep retrying.
TRANSIENT_OVERRIDE_MARKERS = (
    "content isn't available",                           # "Video unavailable. This content isn't available."
    "try again later",
)


def classify_failure(message):
    """
    'permanent' (fail + ack: retrying cannot help), 'bot_check' (retryable across
    proxies; non-retryable only once the downloader's full attempt budget is spent), or
    'retry' (anything else: leave to redelivery as before).
    """
    text = (message or '').replace('\u2019', "'").lower()
    if any(marker in text for marker in BOT_CHECK_MARKERS):
        return 'bot_check'
    if any(marker in text for marker in TRANSIENT_OVERRIDE_MARKERS):
        return 'retry'
    if any(marker in text for marker in PERMANENT_FAILURE_MARKERS):
        return 'permanent'
    return 'retry'


def resolve_quality(value):
    """Request `quality`; absent means standard, anything unknown is standard with a warning."""
    if value is None:
        return 'standard'
    if value in QUALITIES:
        return value
    logger.warning(f"Unknown quality {value!r}; using 'standard'")
    return 'standard'


def resolve_language(value):
    """Request `language`, defaulting to 'en'."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return 'en'


def check_duration(duration_seconds):
    """Refuse a video over MAX_VIDEO_DURATION_SECONDS before paying for it."""
    if duration_seconds and duration_seconds > MAX_VIDEO_DURATION_SECONDS:
        raise NonRetryableError(
            f"Video is {int(round(duration_seconds))}s, over the {MAX_VIDEO_DURATION_SECONDS}s limit")


def probe_video(video_url, work_dir):
    """
    yt-dlp metadata (duration, title, channel, upload date) without downloading anything.

    Returns None when extraction fails; the job then goes straight to the audio download,
    which has its own retries, and the duration cap is checked on the downloaded audio.
    """
    try:
        opts = build_probe_opts(work_dir)
        info, _ = extract_with_bot_check_retry(opts, video_url, proxied=bool(opts.get('proxy')), download=False)
        return info
    except Exception as e:
        if classify_failure(str(e)) == 'permanent':
            # Gated, gone or blocked: downloading would fail the same way.
            raise NonRetryableError(str(e)) from e
        logger.warning(f"Pre-download probe failed for {video_url}: {e}")
        return None


def write_transcript(work_dir, video_info, final_transcript):
    result_file_path = os.path.join(work_dir, f"transcript_{video_info['id'] or 'result'}.json")
    with open(result_file_path, 'w', encoding='utf-8') as f:
        json.dump(final_transcript, f, indent=2)
    logger.info(f"Saved results to {result_file_path}")
    return result_file_path


def max_delivery_attempts():
    """
    How many deliveries a retryable failure gets, from YTDLP_MAX_DELIVERY_ATTEMPTS (issue #17).
    Unset or empty -> 5; anything that is not a positive integer -> 5 with a warning, so a typo
    never stops a worker.
    """
    raw = os.environ.get('YTDLP_MAX_DELIVERY_ATTEMPTS', '').strip()
    if not raw:
        return DEFAULT_MAX_DELIVERY_ATTEMPTS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        logger.warning(f"YTDLP_MAX_DELIVERY_ATTEMPTS={raw!r} is not a positive integer; "
                       f"using {DEFAULT_MAX_DELIVERY_ATTEMPTS}")
        return DEFAULT_MAX_DELIVERY_ATTEMPTS
    return value


# Failed deliveries per message id, for subscriptions without a dead-letter policy (there
# message.delivery_attempt is None). Bounded; an entry is dropped when its message is acked.
# A worker restart resets it, so the budget restarts at 1 (a dead-letter policy removes that).
_failed_deliveries = {}
_FAILED_DELIVERIES_MAX_ENTRIES = 1000


def delivery_attempt_for(message):
    """
    The attempt number of this delivery, counted when it fails: Pub/Sub's own
    message.delivery_attempt when the subscription provides it, else the in-process counter.
    """
    attempt = getattr(message, 'delivery_attempt', None)
    if attempt is not None:
        return attempt
    message_id = message.message_id
    attempt = _failed_deliveries.pop(message_id, 0) + 1
    _failed_deliveries[message_id] = attempt  # re-inserted: newest last
    while len(_failed_deliveries) > _FAILED_DELIVERIES_MAX_ENTRIES:
        del _failed_deliveries[next(iter(_failed_deliveries))]
    return attempt


def ack_message(message):
    """Ack, and forget the message's failed-delivery count."""
    _failed_deliveries.pop(getattr(message, 'message_id', None), None)
    message.ack()


def process_message(message):
    """
    Process a single Pub/Sub message
    
    Args:
        message: Pub/Sub message
    """
    temp_dirs = []
    start_time = time.time()
    message_id = None
    video_url = None
    db_video_id = None
    correlation = None
    
    try:
        message_id = message.message_id
        logger.info(f"Processing message {message_id}")
        
        # Parse message data
        data = json.loads(message.data.decode('utf-8'))
        
        # Handle both direct video_url and nested structure
        video_url = data.get('video_url')
        
        # If video_url is not directly in the data, check if it's in a nested 'video' object
        if not video_url and 'video' in data and isinstance(data['video'], dict):
            video_url = data['video'].get('url')

        # Extract DB UUID from request payload (Option A, D-07/D-08)
        # Falls back to None for legacy/manual/demo requests that lack the nested 'video' object
        db_video_id = data['video'].get('id') if isinstance(data.get('video'), dict) else None

        # Opaque routing context from the publisher ({video_id, job_id, cache_id,
        # content_source_id}). Echoed back unchanged on the completion so the API service
        # routes by exact ids instead of looking the YouTube ID up across tenants.
        correlation = data.get('correlation') if isinstance(data.get('correlation'), dict) else None
        if not db_video_id and correlation:
            db_video_id = correlation.get('video_id')

        if not video_url:
            logger.error("Message missing video_url or video.url")
            logger.error(f"Message data: {data}")
            ack_message(message)  # Acknowledge to avoid reprocessing the same invalid message
            return
        
        # Get model type from message data or use default
        model_type = data.get('model_type', DEFAULT_MODEL_TYPE)
        model_version = data.get('model_version')
        
        # Extract custom parameters
        use_wav = data.get('use_wav', USE_WAV_FORMAT)

        # T2 request contract: quality picks captions-first vs Whisper; model_type still
        # picks which Whisper.
        quality = resolve_quality(data.get('quality'))
        language = resolve_language(data.get('language'))
        logger.info(f"Quality: {quality}, language: {language}")

        # Create a unique ID for this processing run
        run_id = str(uuid.uuid4())
        
        # Video metadata
        video_info = {
            "url": video_url,
            "id": extract_video_id(video_url),
            "title": "",
            "upload_date": ""
        }
        
        # Create a temporary directory for processing
        work_dir = tempfile.mkdtemp()
        temp_dirs.append(work_dir)
        
        # Initial progress update - Starting
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=0,
            current_stage="download",
            stage_progress_percent=0,
            start_time=start_time,
            db_video_id=db_video_id
        )

        # 0. Probe metadata and refuse over-long videos before downloading anything
        info = probe_video(video_url, work_dir)
        if info:
            video_info["title"] = info.get("title") or ""
            video_info["upload_date"] = format_upload_date(info.get("upload_date"))
            check_duration(info.get("duration"))
        probed_duration = info.get("duration") if info else None
        channel_title = (info.get("channel") or info.get("uploader")) if info else None

        # 0b. Captions first for standard quality: no download, no Replicate
        if quality == 'standard' and info and captions_enabled():
            # The probe already lists the caption tracks: pick from it, download one.
            captions = fetch_captions(video_url, language, work_dir=work_dir, info=info)
            if captions:
                # The probe may know the video but not its duration; the caption fetch's
                # own metadata is then the only duration we have, and it is capped too.
                duration = probed_duration or captions["duration_seconds"]
                check_duration(duration)
                publish_progress(
                    message_id=message_id,
                    video_url=video_url,
                    status="processing",
                    progress_percent=50,
                    current_stage="captions",
                    stage_progress_percent=50,
                    start_time=start_time,
                    db_video_id=db_video_id
                )
                result_file_path = write_transcript(work_dir, video_info, captions["segments"])
                result_url = upload_results(result_file_path, BUCKET_NAME, message_id)
                publish_progress(
                    message_id=message_id,
                    video_url=video_url,
                    status="processing",
                    progress_percent=90,
                    current_stage="captions",
                    stage_progress_percent=100,
                    start_time=start_time,
                    db_video_id=db_video_id
                )
                publish_completion_result(
                    message_id=message_id,
                    video_url=video_url,
                    status="completed",
                    transcript_location=f"gs://{BUCKET_NAME}/{message_id}/results/{os.path.basename(result_file_path)}",
                    db_video_id=db_video_id,
                    correlation=correlation,
                    transcript_source="captions",
                    language=captions["language"],
                    duration_seconds=int(round(duration)) if duration else None,
                    title=captions["title"] or video_info["title"] or None,
                    channel_title=captions["channel_title"] or channel_title,
                )
                ack_message(message)
                logger.info(f"Successfully processed message {message_id} from {captions['kind']} captions "
                            f"({captions['language']}); results at {result_url}")
                return
            logger.info("No captions, falling back to Whisper")
        elif quality == 'standard' and info:
            logger.info("Captions disabled (CAPTIONS_ENABLED=false); using Whisper")
        elif quality == 'standard':
            logger.info("Metadata probe failed; skipping captions and going straight to Whisper")

        # 1. Download video
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=5,
            current_stage="download",
            stage_progress_percent=20,
            start_time=start_time,
            db_video_id=db_video_id
        )

        try:
            audio_path, desc_path = download_with_slot(video_url, work_dir)
        except Exception as e:
            # Bot check: the downloader already walked the proxy pool, a redelivery would hit
            # the same wall. Permanent: the video is gated, gone or blocked.
            if classify_failure(str(e)) in ('bot_check', 'permanent'):
                raise NonRetryableError(str(e)) from e
            raise

        # Without a probed duration (no probe, or a probe that lacked one), enforce the cap
        # on the downloaded audio, before any chunk upload or Replicate spend
        audio_duration = None
        if not probed_duration:
            audio_duration = get_audio_duration(audio_path)
            check_duration(audio_duration)

        # Without the probe, take title/date from the downloader's description file
        if not info:
            try:
                with open(desc_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.lower().startswith('title:'):
                            video_info["title"] = line.split(":", 1)[1].strip()
                            break
                        if line.lower().startswith('upload date:'):
                            video_info["upload_date"] = line.split(":", 1)[1].strip()
            except Exception as e:
                logger.warning(f"Error reading description file: {e}")

        # Download complete progress update
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=15,
            current_stage="download",
            stage_progress_percent=100,
            start_time=start_time,
            db_video_id=db_video_id
        )

        # 2. Split audio into chunks
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=20,
            current_stage="chunking",
            stage_progress_percent=0,
            start_time=start_time,
            db_video_id=db_video_id
        )
        
        chunks = split_audio(audio_path, work_dir, chunk_length=CHUNK_LENGTH_SECONDS, use_wav=use_wav)
        
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=30,
            current_stage="chunking",
            stage_progress_percent=100,
            start_time=start_time,
            db_video_id=db_video_id
        )

        # 3. Upload chunks to GCS
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=35,
            current_stage="uploading",
            stage_progress_percent=0,
            start_time=start_time,
            db_video_id=db_video_id
        )
        
        chunks = upload_chunks(chunks, AUDIO_CHUNKS_BUCKET, message_id)
        
        # Check if all chunks were uploaded successfully
        failed_uploads = sum(1 for chunk in chunks if chunk.get("upload_failed", False))
        if failed_uploads > 0:
            logger.warning(f"{failed_uploads} of {len(chunks)} chunks failed to upload")
            
            if failed_uploads == len(chunks):
                raise Exception("All chunks failed to upload")
        
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=45,
            current_stage="uploading",
            stage_progress_percent=100,
            start_time=start_time,
            db_video_id=db_video_id
        )

        # 4. Transcribe chunks
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=50,
            current_stage="transcription",
            stage_progress_percent=0,
            start_time=start_time,
            db_video_id=db_video_id
        )
        
        # Create a progress tracking callback
        def transcription_progress_callback(progress):
            publish_progress(
                message_id=message_id,
                video_url=video_url,
                status="processing",
                progress_percent=int(50 + progress * 0.4),  # 50-90% of overall progress
                current_stage="transcription",
                stage_progress_percent=progress,
                start_time=start_time,
                db_video_id=db_video_id
            )
        
        # Start a thread to periodically update progress during transcription
        stop_progress_monitor = threading.Event()
        
        def monitor_progress():
            progress = 0
            while not stop_progress_monitor.is_set() and progress < 100:
                transcription_progress_callback(progress)
                logger.info(f"Transcription background progress update: {progress}% complete")
                progress += 5  # Increment by 5% each time
                progress = min(progress, 95)  # Never reach 100% in monitoring thread
                stop_progress_monitor.wait(30)  # Update every 30 seconds
        
        progress_thread = threading.Thread(target=monitor_progress)
        progress_thread.daemon = True
        progress_thread.start()
        
        try:
            # Transcribe chunks
            transcription_results = transcribe_chunks_parallel(
                chunks, 
                model_type=model_type, 
                model_version=model_version
            )
            
            # Signal progress monitor to stop
            stop_progress_monitor.set()
            
            # Wait for thread to terminate
            progress_thread.join(timeout=5)
            
            # Check if we have results
            if not transcription_results:
                raise Exception("No transcription results were returned")
            
            # Count failed transcriptions
            failed_transcriptions = sum(1 for result in transcription_results if result.get("failed", False))
            if failed_transcriptions > 0:
                logger.warning(f"{failed_transcriptions} of {len(transcription_results)} transcription tasks failed")
            
        except Exception as e:
            # Make sure to signal the progress monitor to stop
            stop_progress_monitor.set()
            if progress_thread.is_alive():
                progress_thread.join(timeout=5)
            raise
        
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=90,
            current_stage="transcription",
            stage_progress_percent=100,
            start_time=start_time,
            db_video_id=db_video_id
        )

        # 5. Combine results and format output
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=92,
            current_stage="processing",
            stage_progress_percent=0,
            start_time=start_time,
            db_video_id=db_video_id
        )
        
        # Log information about the transcription results
        logger.info(f"Model type used: {model_type}")
        logger.info(f"Transcription results count: {len(transcription_results)}")
        
        final_transcript = combine_transcription_results(transcription_results, video_info)

        # Log results of the combination
        logger.info(f"Final transcript entries count: {len(final_transcript)}")
        if not final_transcript:
            logger.error("CRITICAL: Final transcript is empty!")
            chunk_errors = [
                r.get("error", "unknown error") for r in transcription_results if r.get("failed")
            ]
            error_detail = "; ".join(chunk_errors) if chunk_errors else "no transcribable segments produced"
            raise RuntimeError(f"Transcription produced no segments: {error_detail}")
        else:
            logger.info(f"First transcript entry sample: {final_transcript[0]}")
        
        # Save combined results
        result_file_path = write_transcript(work_dir, video_info, final_transcript)

        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=95,
            current_stage="processing",
            stage_progress_percent=100,
            start_time=start_time,
            db_video_id=db_video_id
        )

        # 6. Upload results to GCS
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=97,
            current_stage="finalizing",
            stage_progress_percent=0,
            start_time=start_time,
            db_video_id=db_video_id
        )
        
        result_url = upload_results(result_file_path, BUCKET_NAME, message_id)
        
        # 7. Clean up audio chunks from GCS
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=88,
            current_stage="cleanup",
            stage_progress_percent=0,
            start_time=start_time,
            db_video_id=db_video_id
        )
        
        # Delete audio chunks now that we have the final transcript
        deleted_count = delete_gcs_chunks(AUDIO_CHUNKS_BUCKET, message_id)
        logger.info(f"Cleanup completed: {deleted_count} audio chunks deleted from GCS")
        
        # Final progress update - Transcription completed (90%)
        # Memory import will handle 90% → 100%
        publish_progress(
            message_id=message_id,
            video_url=video_url,
            status="processing",
            progress_percent=90,
            current_stage="transcription_completed",
            stage_progress_percent=100,
            start_time=start_time,
            db_video_id=db_video_id
        )
        
        # Publish completion result for memory import processing
        transcript_gcs_path = f"gs://{BUCKET_NAME}/{message_id}/results/{os.path.basename(result_file_path)}"
        if probed_duration:
            duration_seconds = int(round(probed_duration))
        else:
            duration_seconds = int(audio_duration) if audio_duration else None
        publish_completion_result(
            message_id=message_id,
            video_url=video_url,
            status="completed",
            transcript_location=transcript_gcs_path,
            db_video_id=db_video_id,
            correlation=correlation,
            transcript_source="whisper",
            language=language,
            duration_seconds=duration_seconds,
            title=video_info["title"] or None,
            channel_title=channel_title,
        )
        
        # Acknowledge the message
        ack_message(message)
        logger.info(f"Successfully processed message {message_id}")
        logger.info(f"Results available at: {result_url}")
        logger.info(f"Audio chunks cleanup: {deleted_count} files removed from GCS")
        
    except Exception as e:
        logger.error(f"Error processing message: {e}")
        # Report error progress
        if video_url and message_id:
            # Issue #17: a retryable failure with attempts left is nacked so the slot frees and
            # Pub/Sub redelivers it; the API service sees final=False and does not refund. Every
            # other failure is final: failed result, ack. Don't retry if a retry cannot succeed,
            # or once transcription ran (Whisper was paid for).
            attempt = delivery_attempt_for(message)
            max_attempts = max_delivery_attempts()
            if isinstance(e, NonRetryableError):
                final, reason = True, "non-retryable failure"
            elif 'transcription_results' in locals():
                final, reason = True, "failed after transcription"
            elif attempt >= max_attempts:
                final, reason = True, "out of attempts"
            else:
                final, reason = False, "retryable failure"
            logger.info(f"Failure of message {message_id}: attempt {attempt}/{max_attempts}, final={final}, "
                        f"action={'ack' if final else 'nack'} ({reason})")

            publish_progress(
                message_id=message_id,
                video_url=video_url,
                status="failed",
                progress_percent=0,
                current_stage="error" if final else "retrying",
                stage_progress_percent=0,
                start_time=start_time,
                error=str(e),
                db_video_id=db_video_id,
                final=final,
                attempt=attempt,
                attempt_limit=max_attempts
            )

            if final:
                # Publish failure result for memory import processing
                publish_completion_result(
                    message_id=message_id,
                    video_url=video_url,
                    status="failed",
                    error=str(e),
                    db_video_id=db_video_id,
                    correlation=correlation
                )
                ack_message(message)
            else:
                message.nack()
        else:
            # If we can't even extract the message ID and URL, just ack the message
            logger.warning("Couldn't extract message_id or video_url, acknowledging to prevent infinite retry")
            ack_message(message)
    finally:
        # Cleanup temp directories
        for dir_path in temp_dirs:
            try:
                if dir_path and os.path.exists(dir_path):
                    logger.info(f"Cleaning up directory: {dir_path}")
                    import shutil
                    shutil.rmtree(dir_path)
            except Exception as e:
                logger.warning(f"Error cleaning up directory {dir_path}: {e}")

def check_environment():
    """
    Check if all required environment variables are set
    
    Returns:
        True if all required variables are set, False otherwise
    """
    required_vars = ['PROJECT_ID', 'SUBSCRIPTION_ID', 'BUCKET_NAME', 'REPLICATE_API_TOKEN']
    missing_vars = [var for var in required_vars if not os.environ.get(var)]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {', '.join(missing_vars)}")
        logger.error("Please set these variables and restart the service")
        return False
    
    # Check model environment variables
    if not OPENAI_WHISPER:
        logger.warning("OPENAI_WHISPER environment variable not set")
    
    if not FAST_WHISPER:
        logger.warning("FAST_WHISPER environment variable not set")
    
    if not OPENAI_WHISPER and not FAST_WHISPER:
        logger.error("No model environment variables set")
        return False
    
    logger.info(f"Environment check passed")
    logger.info(f"PROJECT_ID: {PROJECT_ID}")
    logger.info(f"SUBSCRIPTION_ID: {SUBSCRIPTION_ID}")
    logger.info(f"BUCKET_NAME: {BUCKET_NAME}")
    logger.info(f"AUDIO_CHUNKS_BUCKET: {AUDIO_CHUNKS_BUCKET}")
    logger.info(f"CHUNK_LENGTH_SECONDS: {CHUNK_LENGTH_SECONDS}")
    logger.info(f"MAX_CONCURRENT_UPLOADS: {MAX_CONCURRENT_UPLOADS}")
    logger.info(f"MAX_CONCURRENT_TRANSCRIPTIONS: {MAX_CONCURRENT_TRANSCRIPTIONS}")
    logger.info(f"DEFAULT_MODEL_TYPE: {DEFAULT_MODEL_TYPE}")
    logger.info(f"USE_WAV_FORMAT: {USE_WAV_FORMAT}")
    
    # Check model configurations
    try:
        openai_model_id, openai_version, _ = get_model_info("openai")
        logger.info(f"OpenAI Whisper model: {openai_model_id}:{openai_version}")
    except:
        logger.warning("OpenAI Whisper model not properly configured")
    
    try:
        fast_model_id, fast_version, _ = get_model_info("fast")
        logger.info(f"Fast Whisper model: {fast_model_id}:{fast_version}")
    except:
        logger.warning("Fast Whisper model not properly configured")
    
    # Check progress topic configuration
    if PROGRESS_TOPIC_ID:
        logger.info(f"Progress reporting enabled to topic: {PROGRESS_TOPIC_ID}")
        # Test if we can create a publisher client for the topic
        try:
            publisher = pubsub_v1.PublisherClient()
            topic_path = publisher.topic_path(PROJECT_ID, PROGRESS_TOPIC_ID)
            logger.info(f"Progress updates will be published to: {topic_path}")
        except Exception as e:
            logger.error(f"Error setting up progress publisher: {e}")
    else:
        logger.warning("Progress reporting disabled (PROGRESS_TOPIC_ID not set)")
    
    # Check results topic configuration
    if RESULTS_TOPIC_ID:
        logger.info(f"Results publishing enabled to topic: {RESULTS_TOPIC_ID}")
        # Test if we can create a publisher client for the topic
        try:
            publisher = pubsub_v1.PublisherClient()
            topic_path = publisher.topic_path(PROJECT_ID, RESULTS_TOPIC_ID)
            logger.info(f"Completion results will be published to: {topic_path}")
        except Exception as e:
            logger.error(f"Error setting up results publisher: {e}")
    else:
        logger.warning("Results publishing disabled (RESULTS_TOPIC_ID not set)")
    
    return True

def make_sigterm_handler(streaming_pull_future):
    """
    SIGTERM (pod termination): stop pulling, let in-flight messages finish, then exit.

    Readiness goes false at once. cancel() stops the stream and nacks messages that were
    pulled but not started; because the subscription is opened with
    await_callbacks_on_shutdown=True, the main thread's result() only returns once every
    running process_message has finished and acked. A second SIGTERM is a no-op.
    """
    state = {"handled": False}

    def handle_sigterm(signum=None, frame=None):
        global service_ready
        if state["handled"]:
            return
        state["handled"] = True
        service_ready = False
        logger.info("SIGTERM received: stopped pulling messages; waiting for in-flight messages to finish")
        streaming_pull_future.cancel()

    return handle_sigterm


def main():
    """Main processing loop"""
    global service_ready, service_healthy
    
    # Check environment variables
    if not check_environment():
        sys.exit(1)
    
    logger.info("Starting video transcription service")
    if _download_concurrency_warning:
        logger.warning(_download_concurrency_warning)
    logger.info(f"Messages at once: {MAX_MESSAGES}; downloads at once: {DOWNLOAD_CONCURRENCY}")

    # WHISPER_PIN R3: name a dead Whisper pin at boot. In a thread, so a slow Replicate never delays readiness.
    threading.Thread(target=check_whisper_pins, name="whisper-pin-check", daemon=True).start()
    
    # Start health server first
    try:
        health_server = start_health_server()
        logger.info("Health endpoints available at /health and /ready")
    except Exception as e:
        logger.error(f"Failed to start health server: {e}")
        sys.exit(1)
    
    # Create Pub/Sub subscriber client
    try:
        subscriber = pubsub_v1.SubscriberClient()
        subscription_path = subscriber.subscription_path(PROJECT_ID, SUBSCRIPTION_ID)
        
        # Configure flow control to limit concurrent messages
        flow_control = pubsub_v1.types.FlowControl(max_messages=MAX_MESSAGES)
        
        def callback(message):
            process_message(message)
        
        # Subscribe to the subscription
        streaming_pull_future = subscriber.subscribe(
            subscription_path, callback=callback, flow_control=flow_control,
            await_callbacks_on_shutdown=True
        )
        signal.signal(signal.SIGTERM, make_sigterm_handler(streaming_pull_future))
        
        # Mark service as ready once Pub/Sub subscription is active
        service_ready = True
        logger.info(f"Service ready - listening for messages on {subscription_path}")
        
    except Exception as e:
        logger.error(f"Failed to set up Pub/Sub subscription: {e}")
        service_healthy = False
        sys.exit(1)
    
    try:
        # Keep the main thread from exiting. Returns only after a cancel (SIGTERM) once
        # in-flight callbacks have drained; the pod's terminationGracePeriodSeconds bounds it.
        streaming_pull_future.result()
    except KeyboardInterrupt:
        service_ready = False
        service_healthy = False
        streaming_pull_future.cancel()
        logger.info("Subscription canceled")
    except Exception as e:
        logger.error(f"Streaming pull error: {e}")
        service_ready = False
        service_healthy = False
        streaming_pull_future.cancel()
        raise

    service_healthy = False
    logger.info("Subscription drained after shutdown; exiting")
    sys.exit(0)

if __name__ == "__main__":
    # Parse command line arguments for local testing
    parser = argparse.ArgumentParser(description='Video Transcription Service')
    parser.add_argument('--test', action='store_true', help='Process a test video instead of listening for Pub/Sub messages')
    parser.add_argument('--video-url', type=str, help='YouTube URL to process in test mode')
    parser.add_argument('--model-type', choices=['openai', 'fast'], help='Model type to use (openai or fast)')
    
    args = parser.parse_args()
    
    if args.test:
        logger.info("Running in test mode")
        if not args.video_url:
            logger.error("No video URL provided for test mode. Use --video-url")
            sys.exit(1)
        
        # Check if REPLICATE_API_TOKEN is set
        if not os.environ.get("REPLICATE_API_TOKEN"):
            logger.error("REPLICATE_API_TOKEN environment variable not set")
            sys.exit(1)
        
        try:
            # Simulate a message
            class TestMessage:
                def __init__(self, url):
                    self.message_id = f"test-{int(time.time())}"
                    message_data = {
                        "video_url": url
                    }
                    if args.model_type:
                        message_data["model_type"] = args.model_type
                    self.data = json.dumps(message_data).encode('utf-8')
                
                def ack(self):
                    logger.info("Test message acknowledged")
            
            # Process the test message
            process_message(TestMessage(args.video_url))
            logger.info("Test completed successfully")
        except Exception as e:
            logger.error(f"Test failed: {e}")
            sys.exit(1)
    else:
        main()