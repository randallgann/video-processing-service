import os

import requests

url = "https://api.pyannote.ai/v1/diarize"
API_KEY = os.environ["PYANNOTE_API_KEY"]
file_url = os.environ["AUDIO_FILE_URL"]  # public or signed URL of the audio file
webhook_url = os.environ["DIARIZATION_WEBHOOK_URL"]
headers = {
   "Authorization": f"Bearer {API_KEY}"
}
data = {
    'webhook': webhook_url,
    'url': file_url
}
response = requests.post(url, headers=headers, json=data)

print(response.status_code)
# 200

print(response.json()) 
# {
#  "jobId": "bd7e97c9-0742-4a19-bd5a-9df519ce8c74",
#  "message": "Job added to queue",
#  "status": "pending"
# }
