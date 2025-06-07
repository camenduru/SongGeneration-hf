FROM juhayna/song-generation-levo:v0.1

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

COPY --chown=user ./requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt
RUN git lfs install

COPY --chown=user . /app
CMD ["python3", "app.py"]