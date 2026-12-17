# Build with the tracked source archive described in scripts/README.md.
FROM docker.io/rocm/jax:rocm7.14.1-jax0.9.1-py3.11
WORKDIR /dno
ENV UV_PROJECT_ENVIRONMENT=/opt/venv JAX_PLATFORMS=rocm \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# Keep the JAX and PJRT pair supplied by AMD.
RUN uv pip install --no-cache --python /opt/venv/bin/python \
    jax==0.9.1 jaxlib==0.9.1 flax==0.12.6 optax==0.2.5 orbax-checkpoint==0.11.33 \
    numpy==2.4.2 scipy==1.17.0 tqdm==4.67.3 matplotlib==3.10.8 pytest==9.0.2

COPY pyproject.toml conftest.py ./
COPY solver/ solver/
COPY models/ models/
COPY train-jax-10m/ train-jax-10m/
COPY scripts/ scripts/
CMD ["python", "-c", "import jax; print(jax.devices())"]
