# CUDA 12.8 build: needed for Blackwell GPUs (RTX PRO 6000). Requires host driver >= 570.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ARG INCLUDE_DATA=1

WORKDIR /app
RUN if [ "$INCLUDE_DATA" = "1" ]; then \
      python -c "import torchvision; torchvision.datasets.Food101('/data', split='train', download=True)" && \
      rm -f /data/food-101.tar.gz && \
      ls /data/food-101/images | wc -l; \
    fi

COPY train.py /app/train.py

ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "/app/train.py"]
CMD ["--max-steps", "1000"]
