# nanoSQL demo Space: Streamlit app on a free CPU. Staged and uploaded by scripts/publish_hf.py.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app/src \
    HF_HOME=/home/user/hf \
    NANOSQL_HOSTED=1 \
    NANOSQL_ADAPTER=/home/user/adapter \
    NANOSQL_DEMOS=/home/user/app/demos \
    NANOSQL_ARTIFACTS=/tmp/nanosql
WORKDIR /home/user/app

# CPU-only torch keeps the image small; then the app's own requirements
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# bake the model into the image: the first visitor doesn't wait for a 3 GB download
RUN python -c "from huggingface_hub import snapshot_download as d; \
d('ankitpokhrel/nanoSQL-Coder-1.5B-RL', local_dir='/home/user/adapter'); d('Qwen/Qwen2.5-Coder-1.5B')"

COPY --chown=user . .

EXPOSE 8501
# XSRF/CORS off: Spaces serve the app inside an iframe, where Streamlit's upload check otherwise fails (403)
CMD ["streamlit", "run", "src/nanosql/app/web.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
