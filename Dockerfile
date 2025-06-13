FROM juhayna/song-generation-levo:hf0613

USER root

RUN yum install -y git-lfs && \
    git lfs install

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

COPY --chown=user ./requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

COPY --chown=user . /app
CMD ["python3", "app.py"]