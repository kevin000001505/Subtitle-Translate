FROM python:3.12-slim
RUN apt-get update && apt-get install -y \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install fastapi uvicorn google-genai pysubs2 requests sacrebleu==2.6.0 opencc-python-reimplemented==0.1.7
RUN pip install ffsubsync "setuptools<=81"
COPY main.py translate_gemma.py subtitle_files.py subtitle_fetch.py media_servers.py jobs.py benchmark.py translations.py subtitle_language.py seerr.py .
# Create the data folder
RUN mkdir -p /app/data && chmod 777 /app/data
EXPOSE 8000
