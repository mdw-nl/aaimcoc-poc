# AAIMCOC encoder: TRIDENT feature extraction plus aaimcoc-pipeline in one image.
# Build from the repository root:
#   docker build --build-arg VARIANT=cpu   -f encoder/Dockerfile -t aaimcoc-encoder:cpu .
#   docker build --build-arg VARIANT=cu128 -f encoder/Dockerfile -t aaimcoc-encoder:cuda .
# See docs/adr/0002-encoder-image-base.md for the choices made here.

ARG PYTHON_IMAGE=python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE}

ARG VARIANT=cu128
ARG TRIDENT_COMMIT=bdeeb74b7eaad8d48bda232bde7de66cae980918
ARG HEST_SEG_REVISION=4d24a57afbc450cac404d5e0b409adb480b1b7e0
ARG RESNET50_REVISION=78f3ecfdb38e06d9b8397f662e7ab8fee96026fa

LABEL org.opencontainers.image.title="aaimcoc-encoder" \
      org.opencontainers.image.description="TRIDENT whole-slide feature extraction for the AAIMCOC federated study" \
      org.opencontainers.image.source="https://github.com/mdw-nl/aaimcoc" \
      nl.mdw.aaimcoc.encoder.variant="${VARIANT}" \
      nl.mdw.aaimcoc.encoder.trident-commit="${TRIDENT_COMMIT}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git libgl1 libglib2.0-0t64 libvips42t64 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_NO_PROGRESS=1

WORKDIR /app
# Third-party dependencies first, so a change to pipeline/ only rebuilds the layers below.
COPY encoder/pyproject.toml encoder/uv.lock /app/encoder/
COPY pipeline/pyproject.toml /app/pipeline/pyproject.toml
RUN cd /app/encoder \
    && uv sync --frozen --no-dev --extra "${VARIANT}" --no-install-package aaimcoc-pipeline \
    && uv cache clean

# The batch script is not part of the TRIDENT wheel; its package shadows the installed one.
RUN git init -q /opt/TRIDENT \
    && git -C /opt/TRIDENT remote add origin https://github.com/mahmoodlab/TRIDENT \
    && git -C /opt/TRIDENT fetch -q --depth 1 origin "${TRIDENT_COMMIT}" \
    && git -C /opt/TRIDENT checkout -q FETCH_HEAD \
    && rm -rf /opt/TRIDENT/.git

# Non-gated weights baked in: tissue segmentation (HEST, GrandQC) and the ResNet50 baseline.
ENV PATH=/app/.venv/bin:${PATH}
RUN HF_HOME=/tmp/hf-build hf download MahmoodLab/hest-tissue-seg \
        deeplabv3_seg_v4.ckpt Tissue_Detection_MPP10.pth GrandQC_MPP1_state_dict.pth \
        --revision "${HEST_SEG_REVISION}" --local-dir /opt/trident-weights/hest-tissue-seg \
    && HF_HOME=/tmp/hf-build hf download timm/resnet50.tv_in1k model.safetensors \
        --revision "${RESNET50_REVISION}" --local-dir /opt/trident-weights/resnet50 \
    && rm -rf /tmp/hf-build /opt/trident-weights/*/.cache
COPY encoder/register_weights.py /opt/register_weights.py
RUN python /opt/register_weights.py /opt/TRIDENT

COPY pipeline /app/pipeline
RUN cd /app/encoder && uv sync --frozen --no-dev --extra "${VARIANT}" && uv cache clean

# Mount points: slides, labels and the output folder are bind mounts; job, hf and cache are
# named volumes. World-writable with the sticky bit so a non-root --user works on Linux; USER
# and LOGNAME exist because such a uid has no passwd entry and torch asks for the user name.
RUN mkdir -p /job /hf /cache /tool /out /slides /inputs \
    && chmod 1777 /job /hf /cache /tool /out

ENV AAIMCOC_TRIDENT_DIR=/opt/TRIDENT \
    AAIMCOC_TRIDENT_PYTHON=/app/.venv/bin/python \
    AAIMCOC_TRIDENT_COMMIT=${TRIDENT_COMMIT} \
    AAIMCOC_ENCODER_VARIANT=${VARIANT} \
    HF_HOME=/hf \
    HF_HUB_CACHE=/hf/hub \
    TORCH_HOME=/hf/torch \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    USER=encoder \
    LOGNAME=encoder \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["aaimcoc-pipeline"]
CMD ["prepare"]
