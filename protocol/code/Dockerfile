FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir \
    "numpy>=1.26" \
    "scipy>=1.12" \
    "pandas>=2.2" \
    "pyarrow>=15.0" \
    "h5py>=3.10" \
    "anndata>=0.10.6" \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.29" \
    "python-multipart>=0.0.9"

COPY protocol/code/dermadepth_math_core.py protocol/code/app_server.py ./protocol/code/
COPY protocol/inputs/dermadepth_reference_v1.npz protocol/inputs/dermadepth_reference_meta.json ./protocol/inputs/
COPY protocol/inputs/demos ./protocol/inputs/demos/

WORKDIR /app/protocol/code
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app_server:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
