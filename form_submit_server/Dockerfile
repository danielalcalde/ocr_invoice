FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install OS packages needed for building Python deps with native extensions
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libfreetype6-dev libjpeg62-turbo-dev libpng-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency metadata first for better caching
COPY . .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r form_submit_server/requirements.txt


# Install ocr_invoice as an editable package so the Flask app can import local changes
RUN pip install --no-cache-dir -e .

EXPOSE 8745

CMD ["python", "-m", "form_submit_server", "--host", "0.0.0.0", "--port", "8745"]
